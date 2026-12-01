#!/usr/bin/env python3
"""Optional precision diagnostics: run with the isolated NumPy/GGUF environment."""
import ctypes as ct
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
from gguf.quants import dequantize
from numerical import compare, likelihood, log_softmax
from precision import Native, metrics, reference
from quality import router_margin, score


class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Native(Path('build-vulkan/bin'))

    def fixture(self, kind):
        values = np.ascontiguousarray(np.sin(np.arange(4*256, dtype=np.float32)*.37).reshape(4, 256))
        block, size = GGML_QUANT_SIZES[kind]
        packed = np.zeros((4, 256//block*size), dtype=np.uint8)
        importance = np.ones(256, dtype=np.float32)
        quantize = self.native.fn('ggml_quantize_chunk', ct.c_size_t,
                                 [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p])
        self.assertEqual(quantize(int(kind), values.ctypes.data, packed.ctypes.data, 0, 4, 256, importance.ctypes.data), packed.nbytes)
        return packed

    def test_decoders(self):
        for kind in (Q.IQ1_S, Q.IQ1_M, Q.IQ2_XXS, Q.IQ4_NL, Q.Q2_K, Q.Q4_K):
            with self.subTest(kind=kind):
                packed = self.fixture(kind)
                np.testing.assert_array_equal(dequantize(packed, kind).ravel(), self.native.decoder(packed, kind, 1024))

    def test_reference_id_scale_association(self):
        packed = np.stack([self.fixture(Q.IQ1_S)]*3)
        values = np.sin(np.arange(2*256, dtype=np.float32)).reshape(2, 1, 256)
        ids = np.array([[2, 0, 2, -1], [1, 2, 0, 1]], dtype=np.int32)
        scales = np.array([[.25], [2], [-3]], dtype=np.float32)
        result = reference(packed, Q.IQ1_S, values, ids, scales)
        weights = dequantize(packed[0], Q.IQ1_S).astype(np.float64)
        for token in range(2):
            for slot, expert in enumerate(ids[token]):
                expected = 0 if expert < 0 else (weights @ values[token, 0].astype(np.float64))*scales[expert]
                np.testing.assert_array_equal(result[token, slot], np.broadcast_to(expected, (4,)))

    def test_native_repeated_strided_scaled_ids(self):
        packed = np.stack([self.fixture(Q.IQ1_S)]*3)
        values = np.sin(np.arange(2*256, dtype=np.float32)*.13).reshape(2, 1, 256)
        ids = np.array([[2, 0, 2, 1], [1, 2, 0, 1]], dtype=np.int32)
        scales = np.array([[.25], [2], [-3]], dtype=np.float32)
        quantized, _ = self.native.activations(values, 'q8_K')
        expected = reference(packed, Q.IQ1_S, quantized, ids, scales)
        actual = self.native.replay(packed, Q.IQ1_S, values, ids, scales, 'CPU', strided=True)
        self.assertLess(metrics(expected, actual)['max_abs'], 5e-4)
        with self.assertRaises(ValueError):
            self.native.replay(packed, Q.IQ1_S, values, ids+3, scales, 'CPU')

    def test_teacher_target_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for position in (1, 2):
                file = str(position)+'.bin'
                np.array([3., 2., 1.], dtype=np.float32).tofile(root/file)
                rows.append({'tokens': [0, 1, 2], 'token_position': position, 'vocab_size': 3, 'file': file})
            (root/'sequence.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            report = score(root, root)
            self.assertEqual(report['summary']['scored_tokens'], 1)
            self.assertEqual(report['summary']['mean_nll_delta'], 0.)
            self.assertEqual(report['positions'][0]['target'], 2)
            self.assertNotIn('target', report['positions'][1])

    def test_router_boundary(self):
        result = router_margin([1., 3., 2., 2.], 2)
        self.assertEqual(result['selected'], [1, 2])
        self.assertEqual(result['boundary_margin'], 0.)
        with self.assertRaises(ValueError):
            router_margin([1., 2.], 2)

    def test_activation_encoding(self):
        values = np.zeros((2, 1, 256), dtype=np.float32)
        for kind in ('q8_K', 'q8_1'):
            reconstructed, correction = self.native.activations(values, kind)
            np.testing.assert_array_equal(reconstructed, values)
            if correction is not None:
                np.testing.assert_array_equal(correction, 0)
        values[:] = .1
        reconstructed, correction = self.native.activations(values, 'q8_1')
        self.assertEqual(correction.shape, (2, 1, 8))
        self.assertGreater(float(np.max(abs(correction))), 0)
        np.testing.assert_allclose(reconstructed.reshape(2, 1, 8, 32).sum(-1)+correction,
                                   np.float16(32*np.float32(.1)), rtol=0, atol=0)

    def test_stable_quality_metrics(self):
        a = np.array([10000., 9999., -10000.])
        np.testing.assert_allclose(log_softmax(a), log_softmax(a-10000), atol=0, rtol=0)
        self.assertAlmostEqual(likelihood(a, 0), np.log1p(np.exp(-1)))
        self.assertEqual(compare(a, a)['kl_reference_to_candidate'], 0)
        self.assertGreater(compare(a, a[::-1])['kl_reference_to_candidate'], 0)
        self.assertEqual(metrics(a, a)['rmse'], 0)
        for invalid in (np.array([]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                log_softmax(invalid)


if __name__ == '__main__':
    unittest.main()
