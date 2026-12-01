#!/usr/bin/env python3
"""Score paired saved teacher-forced logits; this is not a quality acceptance gate."""
import argparse
import json
from pathlib import Path

import numpy as np
from numerical import compare, likelihood, read_sequence


def router_margin(logits, k):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1 or not 0 < k < len(values) or not np.isfinite(values).all():
        raise ValueError('finite router vector and 0 < k < experts required')
    order = np.argsort(-values, kind='stable')
    return {'selected': order[:k].tolist(), 'boundary_margin': float(values[order[k-1]]-values[order[k]])}


def score(reference, candidate):
    a, b = read_sequence(reference), read_sequence(candidate)
    if len(a) != len(b):
        raise ValueError('sequence length differs')
    rows, losses, controls = [], [], []
    for (meta, x), (other, y) in zip(a, b):
        if meta != other or x.size != meta['vocab_size']:
            raise ValueError('token sequence or geometry differs')
        row = {'token_position': meta['token_position'], **compare(x, y)}
        target_position = meta['token_position']+1
        if target_position < len(meta['tokens']):
            target = meta['tokens'][target_position]
            controls.append(likelihood(x, target))
            losses.append(likelihood(y, target))
            row.update(target=target, reference_nll=controls[-1], candidate_nll=losses[-1])
        rows.append(row)
    summary = {'scored_tokens': len(losses), 'reference_nll_sum': sum(controls), 'candidate_nll_sum': sum(losses)}
    for label, values in [('reference', controls), ('candidate', losses)]:
        mean = float(np.mean(values)) if values else None
        summary[label+'_mean_nll'] = mean
        summary[label+'_perplexity'] = float(np.exp(mean)) if mean is not None and mean < 709 else None
    summary['mean_nll_delta'] = float(np.mean(np.array(losses)-controls)) if losses else None
    return {'reference': str(reference), 'candidate': str(candidate), 'positions': rows, 'summary': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = score(args.reference, args.candidate)
    with args.out.open('x') as out:
        json.dump({'status': 'diagnostic only; no full-model acceptance decision', **result}, out, indent=2)


if __name__ == '__main__':
    main()
