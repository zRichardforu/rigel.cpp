#!/usr/bin/env python3
"""Inventory original GGUF ranges using the upstream reader; never modify weights."""
import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gguf-py'))
from gguf import GGUFReader


def inventory(path):
    reader = GGUFReader(path, 'r')
    fields = {k: f.contents() for k, f in reader.fields.items() if not k.startswith('tokenizer.')}
    architecture = fields['general.architecture']
    experts = int(fields.get(architecture + '.expert_count', 0))
    totals = collections.Counter()
    types = collections.Counter()
    tensors = []
    for tensor in reader.tensors:
        name = tensor.name
        shape = [int(x) for x in tensor.shape]
        # Roles use GGUF tensor names, never the model filename.
        routed = '_exps.' in name
        shared = '_shexp.' in name
        role = 'routed' if routed else 'shared' if shared else 'attention_recurrent' if ('.attn_' in name or '.ssm_' in name) else 'other_resident'
        size, offset = int(tensor.n_bytes), int(tensor.data_offset)
        if offset % reader.alignment or offset < reader.data_offset or offset + size > path.stat().st_size:
            raise ValueError('invalid tensor range: ' + name)
        totals[role] += size
        types[tensor.tensor_type.name] += 1
        row: dict[str, Any] = dict(name=name, type=tensor.tensor_type.name, shape=shape, offset=offset, bytes=size, role=role)
        if routed:
            if len(shape) != 3 or shape[2] != experts or size % experts:
                raise ValueError('unsupported routed geometry: ' + name)
            row['expert_slices'] = [dict(expert=i, offset=offset+i*(size//experts), bytes=size//experts) for i in range(experts)]
        tensors.append(row)
    return dict(path=str(path), file_bytes=path.stat().st_size, architecture=architecture,
                metadata=fields, alignment=reader.alignment, data_offset=reader.data_offset,
                tensor_types=types, payload_bytes=totals, mandatory_resident_bytes=sum(v for k, v in totals.items() if k != 'routed'),
                scale_tensors=[t['name'] for t in tensors if 'scale' in t['name']], tensors=tensors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.model.resolve(strict=True)), indent=2))
