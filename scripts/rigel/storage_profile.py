#!/usr/bin/env python3
"""Read system-wide I/O and clock observations; no system settings are changed."""
import argparse
import json
from pathlib import Path
import time


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def snapshot():
    disks = {}
    for line in (read(Path('/proc/diskstats')) or '').splitlines():
        fields = line.split()
        if len(fields) >= 14 and fields[2].startswith(('nvme', 'sd')):
            disks[fields[2]] = dict(zip(('reads', 'merged_reads', 'read_sectors_512', 'read_ms', 'writes', 'merged_writes',
                                       'written_sectors_512', 'write_ms', 'in_flight', 'io_ms', 'weighted_io_ms'), map(int, fields[3:14])))
    paths = []
    for pattern in ('devices/system/cpu/cpu*/cpufreq/scaling_cur_freq', 'class/drm/card*/device/pp_dpm_sclk',
                    'class/drm/card*/device/hwmon/hwmon*/temp*_input', 'class/drm/card*/device/hwmon/hwmon*/power*_average',
                    'class/thermal/thermal_zone*/temp'):
        paths.extend(Path('/sys').glob(pattern))
    return dict(monotonic_seconds=time.monotonic(), disks=disks or None,
                cpu_stat=read(Path('/proc/stat')), io_pressure=read(Path('/proc/pressure/io')),
                sensors={str(path): read(path) for path in paths})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=900)
    args = parser.parse_args()
    for _ in range(args.seconds):
        print(json.dumps(snapshot()), flush=True)
        time.sleep(1)
