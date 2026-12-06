#!/usr/bin/env python3
"""Rebuild related scene partitions from the exact saved per-scene S0 bank segments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    prepared = a.data_dir.resolve()/'prepared'
    manifest = json.loads((prepared/'manifest.json').read_text())
    partitions = json.loads((root/'protocol/scene_partitions.json').read_text())['partitions']
    expected = {k: [f'scene{s}' for s in v] for k, v in partitions['S0'].items()}
    if manifest['splits'] != expected:
        raise ValueError('S0 scene membership/order differs from retained source.')
    blocks = {}
    for split, names in manifest['splits'].items():
        bank = np.load(prepared/f'{split}_bank.npy')
        if bank.shape != (10000*len(names), 31):
            raise ValueError('Unexpected S0 bank shape.')
        for i, scene in enumerate(names):
            blocks[int(scene.removeprefix('scene'))] = bank[i*10000:(i+1)*10000].copy()
    original = {x['scene']: x for x in manifest['scenes']}
    for scene in range(1, 9):
        path = prepared/f'scene{scene}.npy'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != original[f'scene{scene}']['prepared_sha256']:
            raise ValueError(f'Changed original prepared scene: {path}')
        cube = np.load(path, mmap_mode='r').reshape(-1, 31)
        ix = np.random.default_rng(20261119 + scene).choice(len(cube), 10000, replace=False)
        if not np.array_equal(cube[ix], blocks[scene]):
            raise ValueError(f'Original sample block mismatch for scene {scene}.')
    for part in ('S1', 'S2', 'S3'):
        dst = a.output.resolve()/part/'prepared'
        if dst.exists():
            raise FileExistsError(f'Existing partition not overwritten: {dst}')
        dst.mkdir(parents=True)
        for split, scenes in partitions[part].items():
            np.save(dst/f'{split}_bank.npy', np.concatenate([blocks[s] for s in scenes]))
        for scene in range(1, 9):
            name = f'scene{scene}.npy'
            (dst/name).symlink_to(os.path.relpath(prepared/name, dst))
        derived = dict(manifest, splits={k: [f'scene{s}' for s in v] for k, v in partitions[part].items()},
            split_rationale='Related scene-partition sensitivity using the same 10000 original spectra per scene. Partitions are not independent datasets.')
        (dst/'manifest.json').write_text(json.dumps(derived, indent=2) + '\n')
    print('Prepared S1–S3 from exact original samples; relative scene links remain within the chosen data tree.')


if __name__ == '__main__':
    main()
