#!/usr/bin/env python3
"""Select an explicit cache argument from a matching measured allocation envelope."""
import argparse
import json
import math
from pathlib import Path


def select_cache(measurement, identity, device_mib, reserve_mib, manual_mib=None, cache_cap_bytes=None):
    if measurement['identity'] != identity:
        raise ValueError('startup measurements do not match model/configuration identity')
    if min(device_mib, reserve_mib) < 0 or reserve_mib > device_mib:
        raise ValueError('invalid managed budget/reserve')
    # Keep an explicit cache authoritative. Enforcement handles actual admission.
    if manual_mib is not None:
        if manual_mib < 0:
            raise ValueError('negative manual cache')
        return manual_mib
    available = (device_mib-reserve_mib)*1048576
    safe = [x for x in measurement['candidates']
            if type(x['peak_bytes']) is int and 0 < x['peak_bytes'] <= available
            and type(x['cache_mib']) is int and x['cache_mib'] > 0
            and type(x['decode_median']) in (int, float) and math.isfinite(x['decode_median']) and x['decode_median'] > 0
            and (cache_cap_bytes is None or x['cache_mib']*1048576 <= cache_cap_bytes)]
    if not safe:
        raise ValueError('no measured cache fits budget plus reserve; recalibrate or reduce explicit settings')
    return max(safe, key=lambda x: x['decode_median'])['cache_mib']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement', type=Path, required=True)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--device-mib', type=int, required=True)
    parser.add_argument('--reserve-mib', type=int, required=True)
    parser.add_argument('--plan', type=Path, help='optional rigel-inspect advisory plan; automatic selection also respects its cache upper bound')
    parser.add_argument('--auto-cache', action='store_true')
    parser.add_argument('--cache-mib', type=int)
    parser.add_argument('--executable', type=Path, help='optional launch; remaining arguments passed unchanged')
    args, remaining = parser.parse_known_args()
    if not args.auto_cache and args.cache_mib is None:
        parser.error('explicit --auto-cache or --cache-mib required')
    if remaining:
        parser.error('launch arguments must come from the matched identity, not unverified overrides')
    cache_cap = None
    if args.plan:
        plan = json.loads(args.plan.read_text())['plan']
        if plan['device']['effective_limit_bytes'] != args.device_mib*1048576 or plan['cache_upper_bound_bytes'] is None:
            parser.error('advisory device limit differs or cache bound is unknown')
        cache_cap = plan['cache_upper_bound_bytes']
    cache = select_cache(json.loads(args.measurement.read_text()), json.loads(args.identity.read_text()), args.device_mib, args.reserve_mib, args.cache_mib, cache_cap)
    print(json.dumps({'estimated_from_measurements': args.cache_mib is None, 'cache_mib': cache,
                      'device_mib': args.device_mib, 'reserve_mib': args.reserve_mib,
                      'selection': 'manual' if args.cache_mib is not None else 'measured-auto'}), flush=True)
    if args.executable:
        import os
        if os.environ.get('GGML_RIGEL_MEMORY_MODE') != 'enforced' or os.environ.get('GGML_RIGEL_VULKAN1_MIB') != str(args.device_mib):
            parser.error('launch requires matching enforced Vulkan1 budget environment')
        import hashlib
        identity = json.loads(args.identity.read_text())
        artifacts = [(identity['model_path'], identity['model_sha256']), (str(args.executable), identity['executable_sha256'])]
        artifacts += [(lib['path'], lib['sha256']) for lib in identity['libraries']]
        for path, expected in artifacts:
            digest = hashlib.sha256()
            with open(path, 'rb') as data:
                for block in iter(lambda: data.read(1048576), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                parser.error('model/executable checksum differs from calibration')
        loader = {k:os.environ[k] for k in ('LD_LIBRARY_PATH', 'LD_PRELOAD') if k in os.environ}
        if loader != identity.get('loader_environment', {}):
            parser.error('library loader environment differs from calibration')
        controls = {'GGML_RIGEL_MEMORY_MODE', 'GGML_RIGEL_MEMORY_COUNTERS', 'GGML_RIGEL_MEMORY_LOG', 'GGML_RIGEL_HOST_MIB', 'GGML_RIGEL_VULKAN1_MIB', 'GGML_VK_RIGEL_MEMORY_LOG', 'LLAMA_RIGEL_CACHE_METRICS'}
        backend = {k:v for k,v in os.environ.items() if (k.startswith(('GGML_', 'VK_', 'MESA_')) or k == 'DRI_PRIME') and k not in controls}
        if backend != identity.get('backend_environment', {}):
            parser.error('backend environment differs from calibration')
        if any(key.startswith('LLAMA_ARG_') for key in os.environ):
            parser.error('explicit LLAMA_ARG overrides require matching recalibration, not silent removal')
        command = identity['arguments']
        if any(x.startswith('--moe-cache-mib') for x in command):
            parser.error('calibration launch arguments must omit cache size')
        model_flag = '-m' if '-m' in command else '--model'
        if model_flag not in command or Path(command[command.index(model_flag)+1]).resolve() != Path(identity['model_path']).resolve():
            parser.error('launch model differs from calibration')
        os.execv(str(args.executable), [str(args.executable), *command, '--moe-cache-mib', str(cache)])


if __name__ == '__main__':
    main()
