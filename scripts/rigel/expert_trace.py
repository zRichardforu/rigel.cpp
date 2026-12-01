#!/usr/bin/env python3
"""Summarize real upstream MoE traces. Predictions never change execution."""
import argparse
import collections
import importlib.util
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('moe_cache_tune', ROOT / 'scripts/moe-cache-tune.py')
assert spec and spec.loader
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)


def analyze(path):
    n_layer, top_k, groups, records = upstream.read_trace(path)
    selected = collections.defaultdict(list)
    sizes = {layer: g.expert_bytes for g in groups for layer in g.layers}
    for layer, used, ids in records:
        if used <= 0 or len(ids) % used:
            raise ValueError('invalid trace record')
        for start in range(0, len(ids), used):
            selected[layer].append(tuple(ids[start:start + used]))
    layers = {}
    for layer, tokens in selected.items():
        frequency = collections.Counter(e for ids in tokens for e in ids)
        last, gaps, overlap = {}, [], []
        for index, ids in enumerate(tokens):
            for expert in ids:
                if expert in last:
                    gaps.append(index - last[expert])
                last[expert] = index
            if index:
                overlap.append(len(set(ids) & set(tokens[index - 1])))
        split = len(tokens) * 2 // 3
        training = collections.Counter(e for ids in tokens[:split] for e in ids)
        frequent = set(e for e, _ in training.most_common(top_k))
        predictions = {}
        for strategy in ('frequency', 'recent'):
            good = wasted = count = 0
            for index in range(max(split, 1), len(tokens)):
                predicted = frequent if strategy == 'frequency' else set(tokens[index - 1])
                actual = set(tokens[index])
                good += len(predicted & actual)
                wasted += len(predicted - actual) * sizes[layer]
                count += len(predicted)
            predictions[strategy] = dict(predicted=count, correct=good, precision=good/count if count else None,
                                          speculative_unused_logical_bytes=wasted)
        layers[layer] = dict(tokens=len(tokens), frequency=dict(frequency),
                            median_reuse_gap_tokens=statistics.median(gaps) if gaps else None,
                            mean_adjacent_overlap=statistics.mean(overlap) if overlap else None,
                            held_out_predictions=predictions)
    return dict(trace=str(path), n_layer=n_layer, top_k=top_k, records=len(records), layers=layers,
                scope='Access statistics and offline predictions only; no physical SSD throughput or cache pollution measurement')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace), indent=2))
