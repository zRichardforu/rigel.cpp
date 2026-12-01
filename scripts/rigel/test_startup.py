import unittest
from startup import select_cache

class StartupTests(unittest.TestCase):
    def test_selection_and_reserve(self):
        data = {'identity': {'sha':'known'}, 'candidates': [
            {'cache_mib':256,'peak_bytes':1400*1048576,'decode_median':16},
            {'cache_mib':512,'peak_bytes':1700*1048576,'decode_median':20},
            {'cache_mib':640,'peak_bytes':1900*1048576,'decode_median':21}]}
        self.assertEqual(select_cache(data, data['identity'], 2048,192),512)
        self.assertEqual(select_cache(data, data['identity'], 2048,192,1024),1024)
        with self.assertRaises(ValueError): select_cache(data,{},2048,192)
        with self.assertRaises(ValueError): select_cache(data,data['identity'],1024,192)
        with self.assertRaises(ValueError): select_cache(data,data['identity'],2048,-1)

    def test_unknown_measurement_rejected(self):
        for peak, rate in [(0, 20), (100, None), (100, float('nan'))]:
            data = {'identity': {}, 'candidates': [{'cache_mib':1, 'peak_bytes':peak, 'decode_median':rate}]}
            with self.assertRaises(ValueError):
                select_cache(data, {}, 2048, 192)

    def test_advisory_cap_and_manual_priority(self):
        data = {'identity': {}, 'candidates': [
            {'cache_mib':256,'peak_bytes':1400*1048576,'decode_median':16},
            {'cache_mib':512,'peak_bytes':1700*1048576,'decode_median':20}]}
        self.assertEqual(select_cache(data, {}, 2048, 192, cache_cap_bytes=384*1048576), 256)
        self.assertEqual(select_cache(data, {}, 2048, 192, 1024, 384*1048576), 1024)

if __name__ == '__main__': unittest.main()
