import numpy as np
import pytest
import torch

import utils
from utils import TDCSDataset, MONTAGES, create_dataloaders, cohort


def test_items_and_exclusion(cache):
    ds = TDCSDataset(cache, 'Train', roi_size=(32, 32, 32), train=True)
    assert len(ds) == 3 * 2 - 1  # ('101915', 'F3F4') is in EXCLUDE
    assert ('101915', 0) not in ds.items and ('101915', 1) in ds.items
    assert len(TDCSDataset(cache, 'Train', exclude=False)) == 6


def test_vector_convention_and_shapes(cache):
    ds = TDCSDataset(cache, 'Val', roi_size=None)
    for i, (sid, m) in enumerate(ds.items):
        s = ds[i]
        assert s['vector'].shape == (2, 1)
        assert s['vector'][m, 0] == 1 and s['vector'].sum() == 1
        assert s['Name'] == f'{sid}_{MONTAGES[m]}' and s['montage'] == m
        assert s['input_data'].shape == (1, 64, 64, 64) and s['input_data'].dtype == torch.float16
        assert s['label'].dtype == torch.float32
    # F3F4 = [[1],[0]]
    assert MONTAGES[0] == 'F3F4' and ds[0]['vector'].flatten().tolist() == [1.0, 0.0]


def test_train_crop_and_val_deterministic(cache):
    tr = TDCSDataset(cache, 'Train', roi_size=(32, 48, 32), train=True)
    assert tr[0]['input_data'].shape == (1, 32, 48, 32)
    va = TDCSDataset(cache, 'Val', roi_size=(32, 32, 32), train=False)
    assert torch.equal(va[0]['label'], va[0]['label'])  # centre crop, no randomness
    np.random.seed(1); a = va[1]['input_data']
    np.random.seed(2); b = va[1]['input_data']
    assert torch.equal(a, b)


def test_label_clip(cache):
    ds = TDCSDataset(cache, 'Val', label_clip=0.3)
    assert ds[0]['label'].max() <= 0.3 + 1e-7


def test_flip_only_for_f3f4(cache, monkeypatch):
    """With p=1 the paper augmentation must flip F3F4 on axis 0 and never flip C3Fp2."""
    monkeypatch.setattr(utils, 'AUG_PROB', 1.0)
    monkeypatch.setattr(utils, 'SHIFT_OFFSET', 0.0)
    aug = TDCSDataset(cache, 'Val', roi_size=None, train=True, aug='paper')
    ref = TDCSDataset(cache, 'Val', roi_size=None, train=False)
    for i, (_, m) in enumerate(aug.items):
        got, want = aug[i]['label'], ref[i]['label']
        if MONTAGES[m] == 'F3F4':
            assert torch.equal(got, torch.flip(want, dims=[1]))  # axis 0 of the volume = dim 1 of (C, X, Y, Z)
        else:
            assert torch.equal(got, want)


def test_dataloaders(cache):
    tr, va = create_dataloaders(2, cache, 32, 32, 32, num_workers=0)
    b = next(iter(tr))
    assert b['input_data'].shape == (2, 1, 32, 32, 32) and b['vector'].shape == (2, 2, 1)
    assert len(va.dataset) == 2


def test_cohort():
    assert cohort((256, 256, 256)) == 'Old'
    assert cohort(torch.tensor([260, 311, 260])) == 'Young'
