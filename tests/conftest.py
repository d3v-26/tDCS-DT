"""Shared fixtures: a tiny synthetic .npy cache in the layout written by preprocess.py (CPU only, no real data)."""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')


def write_cache(root, split_ids, shape=(64, 64, 64), seed=0):
    """split_ids: {'Train': [...], ...}. Labels are a smooth blob, larger for F3F4 than C3Fp2, all >= 0."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing='ij'))
    for split, ids in split_ids.items():
        d = os.path.join(root, split)
        os.makedirs(d, exist_ok=True)
        for sid in ids:
            t1 = rng.random(shape).astype(np.float16)
            np.save(os.path.join(d, f'{sid}_T1.npy'), t1)
            np.save(os.path.join(d, f'{sid}_affine.npy'), np.diag([0.7, 0.7, 0.7, 1.0]))
            for m, amp in (('F3F4', 1.0), ('C3Fp2', 0.5)):
                c = rng.uniform(-0.3, 0.3, size=3)[:, None, None, None]
                label = amp * np.exp(-((grid - c) ** 2).sum(0) / 0.2)
                label[label < 1e-3] = 0.0
                np.save(os.path.join(d, f'{sid}_J_{m}.npy'), label.astype(np.float32))
        np.save(os.path.join(d, 'ids.npy'), np.array(ids))
    return root


@pytest.fixture
def cache(tmp_path):
    # '101915' has an excluded F3F4 label (utils.EXCLUDE) -> 1 sample dropped from Train.
    return write_cache(str(tmp_path / 'cache'), {'Train': ['101915', 's1', 's2'], 'Val': ['v1'], 'Test': ['t1', 't2']})
