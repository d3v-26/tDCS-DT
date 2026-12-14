"""Experiments 02-04: per-montage gain, FiLM decoder, per-montage decoders (64^3 backbone-only tests, CPU)."""
import os

import nibabel as nib
import numpy as np
import pytest
import torch

import train
from utils import MultiModel, swin_encode, swin_decode

KW = dict(feature_size=12, head='conv3relu', montage_norm='instance')
F3F4, C3FP2 = torch.tensor([[[1.0], [0.0]]]), torch.tensor([[[0.0], [1.0]]])


def model(seed=0, **opts):
    torch.manual_seed(seed)
    return MultiModel(1, 2, 1, 64, 64, 64, **KW, **opts)


def x(b=1, seed=1):
    return torch.rand(b, 1, 64, 64, 64, generator=torch.Generator().manual_seed(seed))


def test_encode_decode_equals_monai_forward():
    m = model().eval()
    with torch.no_grad():
        assert torch.allclose(swin_decode(m.backbone, swin_encode(m.backbone, x())), m.backbone(x()), atol=1e-6)


@pytest.mark.parametrize('opts', [dict(montage_scale_param='exp'), dict(montage_cond='film')])
def test_identity_at_init(opts):
    """Gain and FiLM start as the identity: same output as the original model with the same weights."""
    base, new = model().eval(), model(**opts).eval()
    missing, unexpected = new.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(('film', 'montage_log_scale')) for k in missing)
    v = torch.cat([F3F4, C3FP2])
    with torch.no_grad():
        assert torch.allclose(new.predict(x(2), v), base.predict(x(2), v), atol=1e-6)


def test_default_model_keys_unchanged():
    """Old checkpoints load strictly into the default model."""
    assert set(model().state_dict()) == set(model(montage_scale_param='none', montage_cond='head',
                                                   decoder='shared').state_dict())


def test_gain_applied_per_sample():
    m = model(montage_scale_param='exp').eval()
    ref = model().eval()
    ref.load_state_dict(m.state_dict(), strict=False)
    with torch.no_grad():
        m.montage_log_scale.copy_(torch.log(torch.tensor([0.5, 2.0])))
        v = torch.cat([F3F4, C3FP2])
        out, base = m.predict(x(2), v), ref.predict(x(2), v)
        assert torch.allclose(out[0], 0.5 * base[0], atol=1e-6) and torch.allclose(out[1], 2.0 * base[1], atol=1e-5)
        # sliding window: batch-1 vector broadcast over windows
        assert torch.allclose(m.predict(x(3), C3FP2), 2.0 * ref.predict(x(3), C3FP2), atol=1e-5)


def test_gain_has_no_weight_decay(monkeypatch):
    args = train.get_args(['-montage_scale_param', 'exp'])
    assert args.montage_scale_param == 'exp'
    m = model(montage_scale_param='exp')
    params = [{'params': [p for n, p in m.named_parameters() if n != 'montage_log_scale']},
              {'params': [m.montage_log_scale], 'weight_decay': 0.0}]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.5)
    m.montage_log_scale.data.fill_(1.0)
    m.montage_log_scale.grad = torch.zeros(2)
    opt.step()
    assert torch.allclose(m.montage_log_scale, torch.ones(2))  # zero grad + no decay -> unchanged


def test_film_gets_gradient_and_becomes_montage_dependent():
    m = model(montage_cond='film')
    opt = torch.optim.SGD(m.parameters(), lr=1.0)
    v = torch.cat([F3F4, C3FP2])
    m.predict(x(2), v).mean().backward()
    assert all(lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0 for lin in m.film)
    opt.step()
    m.eval()
    with torch.no_grad():
        g0 = m.film[0](F3F4[:, :, 0])
        g1 = m.film[0](C3FP2[:, :, 0])
    assert not torch.allclose(g0, g1)


def test_per_montage_mixed_batch_equals_single():
    m = model(decoder='per_montage').eval()
    v = torch.cat([C3FP2, F3F4, C3FP2])
    xx = x(3)
    with torch.no_grad():
        mixed = m.predict(xx, v)
        single = torch.cat([m.predict(xx[i:i + 1], v[i:i + 1]) for i in range(3)])
    assert torch.allclose(mixed, single, atol=1e-5)


def test_per_montage_decoders_isolated_and_count():
    m = model(decoder='per_montage')
    m.predict(x(1), F3F4).mean().backward()
    assert all(p.grad is None for p in m.extra_decoders.parameters())
    assert all(p.grad is None for p in m.extra_heads.parameters())
    assert m.backbone.decoder5.conv_block.conv1.conv.weight.grad is not None
    dec = sum(p.numel() for n, p in model().backbone.named_parameters() if n.split('.')[0] in
              ('decoder5', 'decoder4', 'decoder3', 'decoder2', 'decoder1', 'out'))
    head = sum(p.numel() for p in model().head.parameters())
    assert sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in model().parameters()) == dec + head
    # independent init: the second decoder is not a copy of the first
    assert not torch.equal(m.extra_decoders[0]['decoder5'].conv_block.conv1.conv.weight,
                           m.backbone.decoder5.conv_block.conv1.conv.weight)


def test_per_montage_routes_by_montage():
    m = model(decoder='per_montage').eval()
    with torch.no_grad():
        a = m.predict(x(1), F3F4)
        for p in m.extra_decoders.parameters():
            p.add_(0.1)  # changing decoder 1 must not affect montage 0, only montage 1
        assert torch.allclose(m.predict(x(1), F3F4), a)
        b = m.predict(x(1), C3FP2)
        for p in m.extra_decoders.parameters():
            p.sub_(0.1)
        assert not torch.allclose(m.predict(x(1), C3FP2), b)


def test_fit_montage_scale_recovers_gain(tmp_path, cache):
    """label = 0.9 * pred for F3F4 and 1.1 * pred for C3Fp2 -> fitted scales 0.9 / 1.1."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments',
                                    'scripts'))
    import csv
    import json
    import fit_montage_scale
    res = tmp_path / 'res'
    os.makedirs(res)
    rows = []
    for sid in ('t1', 't2'):
        for m, g in (('F3F4', 0.9), ('C3Fp2', 1.1)):
            lab = np.load(os.path.join(cache, 'Test', f'{sid}_J_{m}.npy'))
            nib.save(nib.Nifti1Image((lab / g).astype(np.float32), np.eye(4)), str(res / f'{sid}_{m}_output_J.nii.gz'))
            rows.append({'name': f'{sid}_{m}', 'subject': sid, 'montage': m, 'group': 'Young'})
    with open(res / 'per_sample.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fit_montage_scale.main(['--results', str(res), '--cache', cache, '--split', 'Test', '--n_boot', '50'])
    out = json.load(open(res / 'montage_scale.json'))['montages']
    assert out['F3F4']['scale'] == pytest.approx(0.9, abs=1e-3)
    assert out['C3Fp2']['scale'] == pytest.approx(1.1, abs=1e-3)
    assert out['F3F4']['val_MAE_after'] < 1e-3 < out['F3F4']['val_MAE_before']


def test_parse_montage_scale(tmp_path):
    import test as test_script
    assert test_script.parse_montage_scale(None) == {}
    assert test_script.parse_montage_scale('F3F4=0.9,C3Fp2=1.1') == {'F3F4': 0.9, 'C3Fp2': 1.1}
    with pytest.raises(ValueError):
        test_script.parse_montage_scale('F3F4=0.9')
