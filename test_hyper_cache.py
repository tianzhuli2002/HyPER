#!/usr/bin/env python3
"""Compare HyPER's original HDF5 graph builder with its contiguous cache."""
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from HyPER.data.dataset import HyPERDataset
from HyPER.data.cache import GraphCache, ALL
from omegaconf import OmegaConf
from HyPER.factories import graph_config


def compare(label, a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        print(f"FAIL {label}: not two tensors ({type(a)}, {type(b)})")
        return False
    if a.shape != b.shape or a.dtype != b.dtype:
        print(f"FAIL {label}: shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}")
        return False
    if a.is_floating_point():
        ok = torch.allclose(a, b, rtol=1e-6, atol=1e-7, equal_nan=True)
        if not ok:
            diff = (a - b).abs()
            print(f"FAIL {label}: max absolute difference {diff.nan_to_num().max().item():.6g}")
    else:
        ok = torch.equal(a, b)
        if not ok:
            print(f"FAIL {label}: {int((a != b).sum())} unequal entries")
    if ok:
        print(f" OK  {label}")
    return bool(ok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='Directory containing HDF5 and .cache')
    p.add_argument('--name', required=True, help='Dataset name without .h5')
    p.add_argument('--graph-config', required=True, help='YAML containing input and target graph config')
    p.add_argument('--indices', type=int, nargs='+', default=[10, 25, 100, 200])
    args = p.parse_args()

    cfg = OmegaConf.load(args.graph_config)
    cfg = graph_config(cfg)

    print('Opening original graph builder and existing cache (no rebuild)...', flush=True)
    expected_cache = Path(args.root) / (args.name + '.cache')
    if not (expected_cache / 'metadata.json').is_file():
        p.error(f'Cache not found: {expected_cache}')
    cache = GraphCache(root=args.root, name=args.name, config=cfg)
    original = HyPERDataset(root=args.root, name=args.name, config=cfg)
    indices = args.indices
    if min(indices) < 0 or max(indices) >= len(original):
        p.error(f'Indices outside dataset range 0..{len(original)-1}')

    graphs = [original.processing_chunk(i, i + 1)[0] for i in indices]
    ok = True
    print('\n=== Single-graph tensor comparison ===')
    for i, graph in zip(indices, graphs):
        cached = cache.get(i)
        for key in ALL:
            ok &= compare(f'event={i} {key}', graph[key], cached[key])

    print('\n=== Batched tensor comparison ===')
    try:
        reference = Batch.from_data_list(graphs)
    except Exception as e:
        print('FAIL PyG reference batching:', repr(e))
        print('Check hyperedge_index shape for empty graphs (2x0 versus 3x0).')
        return 1
    cached = cache.batch(indices)
    for key in list(ALL) + ['batch', 'ptr']:
        ok &= compare(f'BATCH {key}', reference[key], cached[key])
    ok &= compare('BATCH num_graphs', torch.tensor(reference.num_graphs), torch.tensor(cached.num_graphs))
    print('\n' + ('PASS: all graph and batch tensors match.' if ok else 'FAIL: differences detected; do not trust cache training yet.'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
