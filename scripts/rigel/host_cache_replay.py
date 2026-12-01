#!/usr/bin/env python3
"""Offline replay of bounded source-demand traces; never changes inference routing."""
import argparse
import collections
import json
from pathlib import Path
from typing import Any


def records(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith('@'):
            continue
        layer, tensor, size, *ids = line.split()
        rows.append((int(layer), tensor, int(size), list(map(int, ids))))
    return rows


def bundles(rows):
    result = []
    group = []
    def finish():
        if not group:
            return
        selected = group[0][3]
        if any(set(row[3]) != set(selected) for row in group):
            raise ValueError('bundle replay requires identical selected sets across layer tensors')
        layer = group[0][0]
        result.append((layer, f'blk.{layer}.bundle', sum(row[2] for row in group), selected))
    for row in rows:
        if group and row[0] != group[0][0]:
            finish(); group = []
        group.append(row)
    finish()
    return result


def replay(rows, budget, policy, training):
    cache = {}
    used = collections.Counter()
    layers = max(1, len({r[0] for r in rows}))
    clock = hits = misses = avoided = reads = evictions = bypass = 0
    frequency = collections.Counter(training)
    resident_peak = 0
    for layer, tensor, size, selected in rows:
        live = set()
        for expert in selected:
            clock += 1
            key = (tensor, expert)
            domain = layer if policy == 'layer-lru' else 0
            cap = budget // layers if policy == 'layer-lru' else budget
            frequency[key] += 1
            if key in cache:
                hits += 1; avoided += size
                cache[key][1] = clock; cache[key][2] += 1
                live.add(key)
                continue
            misses += 1; reads += size
            if size > cap or (policy == 'admission' and frequency[key] < 2):
                bypass += 1
                continue
            while used[domain] + size > cap:
                candidates = [k for k, v in cache.items() if v[3] == domain and k not in live]
                if not candidates:
                    bypass += 1
                    break
                def score(k):
                    value = cache[k]
                    if policy == 'lfu':
                        return (value[2], value[1])
                    if policy == 'byte-lfu':
                        return (value[2] / value[0], value[1])
                    if policy == 'hybrid':
                        return (value[2] / (1 + clock - value[1]), value[1])
                    if policy == 'scan-resistant':
                        return (value[2] > 1, value[1])
                    return (value[1],)
                victim = min(candidates, key=score)
                used[domain] -= cache[victim][0]; del cache[victim]; evictions += 1
            if used[domain] + size <= cap:
                cache[key] = [size, clock, 1, domain]
                used[domain] += size; live.add(key)
                resident_peak = max(resident_peak, sum(used.values()))
    return dict(policy=policy, budget=budget, hits=hits, misses=misses, logical_bytes_avoided=avoided,
                logical_bytes_read=reads, evictions=evictions, bypass=bypass, resident_peak=resident_peak,
                entries=len(cache), native_metadata_bytes=None,
                scope='Offline tensor-slice replay; bypass needs separately bounded staging; physical I/O and metadata allocator overhead unknown')


def reuse(rows):
    events = [(tensor, expert, size, layer) for layer, tensor, size, selected in rows for expert in selected]
    tree = [0] * (len(events) + 1)
    def add(i, value):
        i += 1
        while i < len(tree):
            tree[i] += value; i += i & -i
    def prefix(i):
        total = 0; i += 1
        while i:
            total += tree[i]; i -= i & -i
        return total
    last = {}; distances = []; total = 0
    for index, (tensor, expert, size, layer) in enumerate(events):
        key = (tensor, expert)
        if key in last:
            prior = last[key]; distances.append(total - prefix(prior) + size); add(prior, -size); total -= size
        add(index, size); total += size; last[key] = index
    ordered = sorted(distances)
    return dict(accesses=len(events), repeated=len(distances),
                minimum_required_lru_bytes=min(distances) if distances else None,
                median_required_lru_bytes=ordered[len(ordered)//2] if ordered else None,
                p95_required_lru_bytes=ordered[min(len(ordered)-1, int(len(ordered)*.95))] if ordered else None,
                reuse_fitting_512_mib=sum(d <= 512*1024**2 for d in distances))


def intervals(path):
    reads = []; leases = []; samples = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts[0] == '@read':
            a,b,size = map(int, parts[1:]); reads.append((a,b)); samples.append(b-a)
        elif parts[0] == '@lease':
            leases.append((parts[1],int(parts[2]),int(parts[3])))
    events = [(a,1) for a,b in reads] + [(b,-1) for a,b in reads]
    active = peak = 0; overlap = 0; previous = None
    for stamp,delta in sorted(events):
        if previous is not None and active > 1: overlap += stamp-previous
        active += delta; peak=max(peak,active); previous=stamp
    ordered=sorted(samples)
    return dict(reads=len(reads), peak_concurrent_logical_reads=peak, concurrent_read_interval_ns=overlap,
                read_median_ns=ordered[len(ordered)//2] if ordered else None,
                read_p95_ns=ordered[min(len(ordered)-1,int(len(ordered)*.95))] if ordered else None,
                consumer_leases=len(leases), scope='Timed logical reads, includes page-cache work; lease intervals are consumer wrappers, not native GPU kernel timestamps')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--held-out',type=Path,required=True)
    args=parser.parse_args()
    calibration=records(args.calibration)
    training=collections.Counter((t,e) for l,t,s,ids in calibration for e in ids)
    rows=records(args.held_out)
    output: dict[str, Any] = dict(calibration=str(args.calibration),held_out=str(args.held_out),reuse=reuse(rows),timing=intervals(args.held_out),policies=[])
    for mib in (256,512,1024,2048):
        for policy in ('lru','layer-lru','lfu','byte-lfu','admission','hybrid','scan-resistant'):
            output['policies'].append(replay(rows,mib*1024**2,policy,training))
    bundle_rows=bundles(rows)
    output['expert_bundle_reuse']=reuse(bundle_rows)
    output['expert_bundle_policies']=[replay(bundle_rows,mib*1024**2,policy,[]) for mib in (256,512,1024,2048) for policy in ('lru','layer-lru')]
    output['bundle_scope']='CPU trace only: each contiguous layer group has the same selected IDs in every tensor; bundles load all required tensor slices together. No runtime bundle cache is implemented.'
    print(json.dumps(output,indent=2))
