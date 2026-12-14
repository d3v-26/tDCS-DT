import os

import nibabel as nib
import numpy as np

import preprocess


def _nii(path, arr):
    nib.save(nib.Nifti1Image(arr, np.eye(4)), path)


def test_convert_scales_t1_and_crops_padded_label(tmp_path):
    src, dst = tmp_path / 'raw', tmp_path / 'cache'
    for d in ('T1', 'J_F3F4', 'J_C3Fp2'):
        os.makedirs(src / 'Train' / d)
    os.makedirs(dst / 'Train')
    t1 = (np.arange(20 ** 3, dtype=np.float32).reshape(20, 20, 20) % 97) + 10
    j = np.random.default_rng(0).random((20, 20, 20)).astype(np.float32)
    _nii(src / 'Train' / 'T1' / 'a.nii', t1)
    _nii(src / 'Train' / 'J_F3F4' / 'a.nii', j)
    _nii(src / 'Train' / 'J_C3Fp2' / 'a.nii', np.pad(j, 10))  # ROAST-style padding by 10 per side
    split, sid, ok, msg = preprocess.convert(('Train', 'a', str(src), str(dst), 'float32', False))
    assert ok, msg
    out_t1 = np.load(dst / 'Train' / 'a_T1.npy')
    assert out_t1.dtype == np.float16 and out_t1.min() == 0 and out_t1.max() == 1
    assert np.array_equal(np.load(dst / 'Train' / 'a_J_C3Fp2.npy'), j)


def test_convert_skips_shape_mismatch(tmp_path):
    src, dst = tmp_path / 'raw', tmp_path / 'cache'
    for d in ('T1', 'J_F3F4', 'J_C3Fp2'):
        os.makedirs(src / 'Val' / d)
    os.makedirs(dst / 'Val')
    _nii(src / 'Val' / 'T1' / 'b.nii', np.ones((20, 20, 20), np.float32))
    _nii(src / 'Val' / 'J_F3F4' / 'b.nii', np.ones((20, 20, 21), np.float32))
    _nii(src / 'Val' / 'J_C3Fp2' / 'b.nii', np.ones((20, 20, 20), np.float32))
    _, _, ok, msg = preprocess.convert(('Val', 'b', str(src), str(dst), 'float32', False))
    assert not ok and 'shape mismatch' in msg
