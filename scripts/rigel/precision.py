#!/usr/bin/env python3
"""Selected-expert FP64 references and isolated native GGML replay."""
import argparse
import ctypes as ct
import json
import hashlib
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType, GGML_QUANT_SIZES
from gguf.quants import dequantize, Q4_K


def metrics(reference, candidate):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("matching nonempty finite arrays required")
    e = b-a
    energy = float(np.sum(a*a))
    norms = float(np.linalg.norm(a)*np.linalg.norm(b))
    channel = np.max(np.abs(e.reshape(-1, e.shape[-1])), axis=0)
    return {"max_abs": float(np.max(np.abs(e))), "relative_l2_squared": float(np.sum(e*e)/energy) if energy else None,
            "rmse": float(np.sqrt(np.mean(e*e))), "signed_bias": float(np.mean(e)),
            "cosine": float(np.sum(a*b)/norms) if norms else None,
            "worst_channels": np.argsort(-channel, kind="stable")[:8].tolist()}


def read_tensor(directory, row):
    shape, strides = tuple(reversed(row["shape"])), tuple(reversed(row["strides"]))
    if row["type"] not in ("i32", "f32") or len(shape) != 4 or any(n <= 0 for n in shape) or any(n < 0 for n in strides):
        raise ValueError("unsupported captured tensor")
    path = directory / row["file"]
    if path.resolve().parent != directory.resolve() or path.stat().st_size > 16*1024*1024:
        raise ValueError("capture path/size exceeds diagnostic bounds")
    raw = path.read_bytes()
    return np.ndarray(shape, dtype=np.int32 if row["type"] == "i32" else np.float32, buffer=raw, strides=strides).copy()


class Native:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.base = ct.CDLL(str(self.directory / "libggml-base.so"), mode=ct.RTLD_GLOBAL)
        self.cpu = ct.CDLL(str(self.directory / "libggml-cpu.so"), mode=ct.RTLD_GLOBAL)
        self.vulkan = None

    def fn(self, name, result, args, library=None):
        f = getattr(library or self.base, name)
        f.restype, f.argtypes = result, args
        return f

    def decoder(self, packed, qtype, count):
        block, size = GGML_QUANT_SIZES[qtype]
        if count <= 0 or count % block or count*4 > 64*1024*1024 or packed.nbytes != count//block*size:
            raise ValueError("decoder row geometry exceeds diagnostic bounds")
        output = np.empty(count, dtype=np.float32)
        f = self.fn("dequantize_row_"+qtype.name.lower().replace("_k", "_K"), None, [ct.c_void_p, ct.c_void_p, ct.c_int64])
        f(packed.ctypes.data, output.ctypes.data, count)
        return output

    def activations(self, values, kind):
        if kind not in ("q8_K", "q8_1") or not np.isfinite(values).all() or values.nbytes > 64*1024*1024:
            raise ValueError("invalid activation reference input")
        values = np.ascontiguousarray(values, dtype=np.float32)
        block, size = (256, 292) if kind == "q8_K" else (32, 36)
        if values.shape[-1] % block:
            raise ValueError("activation block mismatch")
        rows = values.reshape(-1, values.shape[-1])
        packed = np.zeros((len(rows), values.shape[-1]//block, size), dtype=np.uint8)
        f = self.fn("quantize_row_"+kind+"_ref", None, [ct.c_void_p, ct.c_void_p, ct.c_int64])
        for i, row in enumerate(rows):
            f(row.ctypes.data, packed[i].ctypes.data, row.size)
        if kind == "q8_K":
            d = packed[..., :4].copy().view('<f4').reshape(packed.shape[:2])
            q = packed[..., 4:260].copy().view(np.int8)
            sums = None
        else:
            d = packed[..., :2].copy().view('<f2').reshape(packed.shape[:2]).astype(np.float32)
            sums = packed[..., 2:4].copy().view('<f2').reshape(packed.shape[:2]).astype(np.float32)
            q = packed[..., 4:].copy().view(np.int8)
        reconstructed = (q.astype(np.float64)*d[..., None]).reshape(values.shape)
        correction = None if sums is None else sums.astype(np.float64)-q.astype(np.float64).sum(axis=-1)*d
        if correction is not None:
            correction = correction.reshape(*values.shape[:-1], values.shape[-1]//32)
        return reconstructed, correction

    def replay(self, packed, qtype, inputs, ids, scales, backend, strided=False, dense=False):
        block, size = GGML_QUANT_SIZES[qtype]
        if inputs.ndim != 3 or ids.ndim != 2 or inputs.shape[0] != ids.shape[0] or inputs.shape[1] not in (1, ids.shape[1]):
            raise ValueError("unsupported activation/ID geometry")
        if packed.ndim != 3 or packed.dtype != np.uint8 or inputs.shape[-1] % block or packed.shape[2] != inputs.shape[-1]//block*size:
            raise ValueError("packed row layout differs from activation geometry")
        if not all(inputs.shape) or not all(ids.shape) or not all(packed.shape) or packed.nbytes > 128*1024*1024 or inputs.nbytes > 64*1024*1024:
            raise ValueError("native replay exceeds diagnostic bounds")
        if ids.size*packed.shape[1]*4 > 16*1024*1024:
            raise ValueError("native output exceeds diagnostic bounds")
        if not np.isfinite(inputs).all() or np.any(ids < -1) or np.any(ids >= packed.shape[0]):
            raise ValueError("invalid activation or expert ID")
        if scales is not None and (scales.shape not in ((packed.shape[0], 1), (packed.shape[0], packed.shape[1])) or not np.isfinite(scales).all()):
            raise ValueError("unsupported scale layout")
        if dense and (packed.shape[0] != 1 or ids.shape[1] != 1 or scales is not None):
            raise ValueError("dense replay supports one unscaled matrix")
        ptr, i64 = ct.c_void_p, ct.c_int64
        class Params(ct.Structure):
            _fields_ = [("mem_size", ct.c_size_t), ("mem_buffer", ptr), ("no_alloc", ct.c_bool)]
        context = self.fn("ggml_init", ptr, [Params])(Params(2*1024*1024, None, True))
        device = buffer = None
        try:
            if backend == "CPU":
                device = self.fn("ggml_backend_cpu_init", ptr, [], self.cpu)()
                self.fn("ggml_backend_cpu_set_n_threads", None, [ptr, ct.c_int], self.cpu)(device, 4)
            else:
                self.vulkan = ct.CDLL(str(self.directory / "libggml-vulkan.so"), mode=ct.RTLD_GLOBAL)
                device = self.fn("ggml_backend_vk_init", ptr, [ct.c_size_t], self.vulkan)(int(backend.removeprefix("Vulkan")))
            if not context or not device:
                raise RuntimeError("backend/context initialization failed")
            tensor3 = self.fn("ggml_new_tensor_3d", ptr, [ptr, ct.c_int, i64, i64, i64])
            tokens, used = ids.shape
            k, m, experts = inputs.shape[-1], packed.shape[1], packed.shape[0]
            # Packed rows retain their original GGML quantization layout.
            w = tensor3(context, int(qtype), k, m, experts)
            x = tensor3(context, 0, k, inputs.shape[1], tokens)
            storage = tensor3(context, int(GGMLQuantizationType.I32), used, tokens*2 if strided else tokens, 1)
            ident = self.fn("ggml_view_2d", ptr, [ptr, ptr, i64, i64, ct.c_size_t, ct.c_size_t])(context, storage, used, tokens, used*8, 0) if strided else storage
            s = None
            if scales is not None:
                s = tensor3(context, 0, scales.shape[1], experts, 1)
                if scales.shape[1] == 1:
                    s = self.fn("ggml_reshape_1d", ptr, [ptr, ptr, i64])(context, s, experts)
            if dense:
                x = self.fn("ggml_reshape_2d", ptr, [ptr, ptr, i64, i64])(context, x, k, tokens)
                out = self.fn("ggml_mul_mat", ptr, [ptr]*3)(context, w, x)
            else:
                out = self.fn("ggml_mul_mat_id_ext", ptr, [ptr]*6)(context, w, x, ident, s, None)
            if not self.fn("ggml_backend_supports_op", ct.c_bool, [ptr, ptr])(device, out):
                raise ValueError("backend explicitly does not support replay operation/layout")
            graph = self.fn("ggml_new_graph_custom", ptr, [ptr, ct.c_size_t, ct.c_bool])(context, 64, False)
            self.fn("ggml_build_forward_expand", None, [ptr, ptr])(graph, out)
            buffer = self.fn("ggml_backend_alloc_ctx_tensors", ptr, [ptr, ptr])(context, device)
            if not buffer:
                raise RuntimeError("replay allocation failed")
            setter = self.fn("ggml_backend_tensor_set", None, [ptr, ptr, ct.c_size_t, ct.c_size_t])
            id_data = np.zeros((tokens*2 if strided else tokens, used), dtype=np.int32)
            id_data[::2 if strided else 1] = ids
            data_pairs = [(w, packed), (x, inputs), (storage, id_data)]
            if scales is not None:
                data_pairs.append((s, scales))
            for tensor, data in data_pairs:
                data = np.ascontiguousarray(data)
                setter(tensor, data.ctypes.data, 0, data.nbytes)
            status = self.fn("ggml_backend_graph_compute", ct.c_int, [ptr, ptr])(device, graph)
            if status:
                raise RuntimeError(f"native compute failed: {status}")
            result = np.empty((tokens, used, m), dtype=np.float32)
            self.fn("ggml_backend_tensor_get", None, [ptr, ptr, ct.c_size_t, ct.c_size_t])(out, result.ctypes.data, 0, result.nbytes)
            return result
        finally:
            if buffer:
                self.fn("ggml_backend_buffer_free", None, [ptr])(buffer)
            if device:
                self.fn("ggml_backend_free", None, [ptr])(device)
            if context:
                self.fn("ggml_free", None, [ptr])(context)


def reference(packed, qtype, inputs, ids, scales=None, correction=None):
    result = np.zeros((*ids.shape, packed.shape[1]), dtype=np.float64)
    for expert in np.unique(ids):
        if expert < 0:
            continue
        weights = dequantize(packed[expert], qtype).astype(np.float64)
        bias = None
        if correction is not None and qtype == GGMLQuantizationType.IQ1_S:
            blocks = packed[expert].reshape(weights.shape[0], -1, 50)
            d = blocks[..., :2].copy().view('<f2').reshape(blocks.shape[:2]).astype(np.float64)
            high = blocks[..., 34:].copy().view('<u2')
            bias = (d[..., None]*(2*((high >> 12)&7)+1)*(np.where(high&0x8000, -.125, .125)-1)).reshape(weights.shape[0], -1)
        if correction is not None and qtype == GGMLQuantizationType.Q4_K:
            blocks = packed[expert].reshape(weights.shape[0], -1, 144)
            dmin = blocks[..., 2:4].copy().view('<f2').reshape(blocks.shape[:2]).astype(np.float64)
            _, minimum = Q4_K.get_scale_min(blocks[..., 4:16].copy().reshape(-1, 12))
            bias = (-dmin[..., None]*minimum.reshape(*blocks.shape[:2], 8)).reshape(weights.shape[0], -1)
        for token, slot in np.argwhere(ids == expert):
            v = inputs[token, slot % inputs.shape[1]].astype(np.float64)
            output = weights @ v
            if bias is not None and correction is not None:
                output += bias @ correction[token, slot % correction.shape[1]]
            if scales is not None:
                output *= scales[expert]
            result[token, slot] = output
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--event', type=int, required=True)
    p.add_argument('--libraries', type=Path, default=Path('build-vulkan/bin'))
    p.add_argument('--backend', default='CPU', choices=['CPU', 'Vulkan0', 'Vulkan1'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--strided', action='store_true')
    p.add_argument('--weight', help='explicit dense weight for replay using the captured output as activation; no captured-output comparison')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in (args.capture/'tensors.jsonl').read_text().splitlines()]
    group = {r['role']:r for r in rows if r['event'] == args.event}
    meta = group['output']; source = meta['sources'][0]
    if args.weight:
        group['src1'] = meta
        source = {'name': args.weight}
        meta = {**meta, 'op': 'MUL_MAT', 'sources': [source, group['src1']]}
    model = GGUFReader(args.model)
    weight = next(t for t in model.tensors if t.name == source['name'])
    dense = meta['op'] == 'MUL_MAT'
    if meta['op'] not in ('MUL_MAT', 'MUL_MAT_ID') or group['src1']['type'] != 'f32':
        raise ValueError('only captured F32-input matrix operations are supported')
    if dense:
        if len(weight.shape) != 2 or len(meta['sources']) != 2:
            raise ValueError('only unscaled dense matrices are supported')
        inputs = read_tensor(args.capture, group['src1']).reshape(-1, 1, group['src1']['shape'][0])
        original_ids = np.zeros((inputs.shape[0], 1), dtype=np.int32)
    else:
        if group['src2']['type'] != 'i32' or len(weight.shape) != 3:
            raise ValueError('indexed replay requires an expert bank and I32 IDs')
        original_ids = read_tensor(args.capture, group['src2']).reshape(-1, group['src2']['shape'][0])
        inputs = read_tensor(args.capture, group['src1']).reshape(-1, group['src1']['shape'][1], group['src1']['shape'][0])
    if np.any(original_ids < -1) or np.any(original_ids >= (weight.shape[2] if not dense else 1)):
        raise ValueError('original expert IDs out of range')
    if inputs.shape[-1] != weight.shape[0] or inputs.nbytes > 64*1024*1024 or len(weight.shape) not in (2,3):
        raise ValueError('unsupported replay geometry')
    unique = np.unique(original_ids[original_ids >= 0])
    if len(unique) > 32 or not len(unique):
        raise ValueError('replay requires 1..32 selected experts')
    if weight.tensor_type not in tuple(GGMLQuantizationType[n] for n in ('IQ1_S','IQ1_M','IQ2_XXS','IQ4_NL','Q2_K','Q4_K')):
        raise ValueError('unsupported reference weight format')
    if weight.data.nbytes // (int(weight.shape[2]) if not dense else 1) * len(unique) > 128*1024*1024:
        raise ValueError('packed bank exceeds diagnostic cap')
    bank = np.stack([weight.data[int(e)] if len(weight.shape)==3 else weight.data for e in unique])
    if bank.nbytes > 128*1024*1024:
        raise ValueError('packed bank exceeds diagnostic cap')
    ids = np.full(original_ids.shape, -1, dtype=np.int32)
    for slot, expert in enumerate(unique):
        ids[original_ids == expert] = slot
    scales = None
    if 'src3' in group:
        raw = read_tensor(args.capture, group['src3'])
        shape = group['src3']['shape']
        if shape == [int(weight.shape[2]), 1, 1, 1]:
            scales = raw.reshape(-1)[unique, None].copy()
        elif shape == [int(weight.shape[1]), int(weight.shape[2]), 1, 1]:
            scales = raw.reshape(int(weight.shape[2]), int(weight.shape[1]))[unique].copy()
        else:
            raise ValueError('unsupported captured scale layout')
    native = Native(args.libraries)
    decoder_errors = []
    for packed in bank:
        decoded = dequantize(packed, weight.tensor_type)
        decoder_errors.append(float(np.max(abs(decoded.ravel()-native.decoder(packed,weight.tensor_type,decoded.size)))))
    if max(decoder_errors) != 0:
        raise RuntimeError(f'decoder mismatch: {max(decoder_errors)}')
    exact = reference(bank, weight.tensor_type, inputs, ids, scales)
    qk, _ = native.activations(inputs, 'q8_K') if inputs.shape[-1]%256==0 else (None,None)
    q1, corrections = native.activations(inputs, 'q8_1')
    refs = {'original_f32_fp64':exact, 'q8_1_reconstructed':reference(bank,weight.tensor_type,q1,ids,scales),
            }
    if weight.tensor_type in (GGMLQuantizationType.IQ1_S, GGMLQuantizationType.Q4_K):
        refs['q8_1_encoded_offset'] = reference(bank,weight.tensor_type,q1,ids,scales,corrections)
    if qk is not None:
        refs['q8_K_reconstructed'] = reference(bank,weight.tensor_type,qk,ids,scales)
    candidate = native.replay(bank, weight.tensor_type, inputs, ids, scales, args.backend,args.strided,dense)
    np.save(args.out/'native.npy',candidate)
    for name,value in refs.items():
        np.save(args.out/(name+'.npy'),value)
    report = {'weight':weight.name,'type':weight.tensor_type.name,'selected_original_experts':unique.tolist(),
              'input_shape':inputs.shape,'output_shape':candidate.shape,'backend':args.backend,'operation':meta['op'],'strided_ids':args.strided,'capture':str(args.capture),'event':args.event,'explicit_weight':args.weight,
              'note':'Q8_1 encoded offset correction is implemented for IQ1_S and Q4_K; other formats use reconstructed values',
              'decoder_max_abs':max(decoder_errors),'packed_bank_bytes':bank.nbytes,
              'model_path':str(args.model.resolve()),'model_bytes':args.model.stat().st_size,
              'packed_bank_sha256':hashlib.sha256(bank.tobytes()).hexdigest(),
              'activations_sha256':hashlib.sha256(inputs.tobytes()).hexdigest(),
              'original_ids_sha256':hashlib.sha256(original_ids.tobytes()).hexdigest(),
              'native_against_reference':{name:metrics(value,candidate) for name,value in refs.items()},
              'activation_error':{name:metrics(exact,value) for name,value in refs.items()},
              'captured_against_replay':None if args.weight else metrics(read_tensor(args.capture,meta).reshape(candidate.shape),candidate)}
    (args.out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
