import math

import pytest
import torch

from utils import mscr_loss, reg_ece_eq2, reg_ece_legacy, reg_ece_unweighted, error_diagnostics, LABEL_BIN_EDGES


def vol(vals):
    return torch.tensor(vals, dtype=torch.float32).view(1, 1, -1, 1, 1)


def test_mscr_masks_background():
    out, lab = vol([5.0, 1.0, 3.0]), vol([0.0, 2.0, 2.0])
    assert mscr_loss(out, lab).item() == pytest.approx((1 + 1) / 2)
    assert mscr_loss(out, torch.zeros_like(lab)).item() == 0.0


def test_eq2_hand_case_and_bound():
    # preds 0,0,1,1 -> 2 non-empty bins (lowest, highest). bias bin0 = mean(0,0)-mean(0,1) = -0.5, bin top = 1-1 = 0
    p, t = vol([0.0, 0.0, 1.0, 1.0]), vol([0.0, 1.0, 1.0, 1.0])
    assert reg_ece_eq2(p, t, num_bins=10).item() == pytest.approx(2 / 4 * 0.5)
    g = torch.Generator().manual_seed(0)
    p, t = torch.rand(2, 1, 8, 8, 8, generator=g), torch.rand(2, 1, 8, 8, 8, generator=g)
    assert reg_ece_eq2(p, t).item() <= (p - t).abs().mean().item() + 1e-7


def test_eq2_has_gradient_legacy_does_not():
    p = torch.rand(1, 1, 4, 4, 4, requires_grad=True)
    t = torch.rand(1, 1, 4, 4, 4)
    assert reg_ece_eq2(p, t).requires_grad
    assert not reg_ece_legacy(p, t).requires_grad
    assert reg_ece_unweighted(p, t).requires_grad


def test_legacy_excludes_top_bin_and_max_voxel():
    # 10 equal-width bins over [0, 9]; top bin [8.1, 9] holds 9 only and is dropped; err = 1 everywhere
    p = vol([float(i) for i in range(10)])
    assert reg_ece_legacy(p, p + 1).item() == pytest.approx(1.0)


def test_error_diagnostics():
    lab = vol([0.0, 0.0, 0.03, 0.15, 0.5, 2.0])
    out = lab + vol([0.1, -0.1, 0.01, -0.05, 0.0, -1.0])
    s, bins = error_diagnostics(out, lab)
    assert s['MAE_mask'] == pytest.approx((0.01 + 0.05 + 0 + 1.0) / 4)
    assert s['p99_label'] == pytest.approx(2.0)  # top voxel of the 4 in the mask
    assert s['p99_relerr'] == pytest.approx(-0.5)
    assert s['hotspot_err_share'] == pytest.approx(1.0 / 1.26)
    assert s['scale_ratio'] == pytest.approx((0.04 + 0.10 + 0.5 + 1.0) / (0.03 + 0.15 + 0.5 + 2.0))
    assert len(bins) == len(LABEL_BIN_EDGES) - 1
    assert bins[0]['count'] == 2 and bins[0]['bias'] == pytest.approx(0.0, abs=1e-7)
    assert bins[-1]['count'] == 1 and bins[-1]['bias'] == pytest.approx(-1.0)
    assert sum(b['count'] for b in bins) == 6
    s0, _ = error_diagnostics(out, torch.zeros_like(lab))  # empty mask
    assert math.isnan(s0['MAE_mask'])
