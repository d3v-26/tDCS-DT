"""End-to-end CPU micro-run on a synthetic cache: train (1 batch) -> resume -> test -> report -> slice panels.

Not a training run (1 batch per epoch on CPU): it only proves that the scripts run together and write every output. Run with `pytest -m slow`.
"""
import os
import subprocess
import sys

import pytest

from conftest import write_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = ['-x', '96', '-y', '96', '-z', '96', '-feature_size', '12', '-sw_batch_size', '1']


def run(args, cwd):
    r = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.mark.slow
def test_micro_run(tmp_path):
    # Volumes as large as the 96^3 crop: test.py centre-crops the input for the montage classifier and does not pad
    # (real volumes are >= 256^3), and 96^3 is the smallest map that classifier accepts.
    cache = write_cache(str(tmp_path / 'cache'), {'Train': ['s1', 's2'], 'Val': ['v1'], 'Test': ['t1', 't2']},
                        shape=(96, 96, 96))
    cwd = str(tmp_path)
    train = [os.path.join(ROOT, 'train.py'), '-root_dir', cache, '-batch_size', '1', '-val_every', '1',
             '-limit_batches', '1', '-num_workers', '0', '-amp', 'none', '-save_path', 'm/m.pth', *COMMON]
    out = run(train + ['-num_epochs', '1'], cwd)
    assert 'val MAE' in out and 'nan' not in out.lower()
    out = run(train + ['-num_epochs', '2', '-resume', 'm/m_last.pth'], cwd)
    assert 'Resumed from' in out
    hist = (tmp_path / 'm' / 'm_history.csv').read_text().splitlines()
    assert hist[0].startswith('epoch,train_L1') and [l.split(',')[0] for l in hist[1:]] == ['1', '2']

    out = run([os.path.join(ROOT, 'test.py'), '-root_dir', cache, '-save_path', 'm/m.pth', '-results_path', 'e2e',
               '-limit', '3', '-amp', 'none', '-sw_batch_size', '1'], cwd)
    assert 'All (n=3)' in out
    res = tmp_path / 'Results' / 'e2e'
    for f in ('per_sample.csv', 'binned.csv', 'summary.json', 't1_F3F4_output_J.nii.gz'):
        assert (res / f).exists(), f

    rep = tmp_path / 'report'
    run([os.path.join(ROOT, 'experiments', 'scripts', 'tdcs_report.py'), '--run', f'M={res}',
         '--history', f"M={tmp_path / 'm' / 'm_history.csv'}", '--out', str(rep)], cwd)
    run([os.path.join(ROOT, 'experiments', 'scripts', 'slice_panels.py'), '--results', str(res), '--cache', cache,
         '--out', str(rep)], cwd)
    assert {'R1_group_bars.png', 'R4_slice_panels.png', 'D2_error_by_magnitude.png', 'summary.md'} <= set(
        os.listdir(rep))


@pytest.mark.slow
def test_variants_and_posthoc_scale(tmp_path):
    """Each montage variant trains 1 batch, saves, and is re-tested from its checkpoint args; exp 01 path:
    test.py -split Val -> fit_montage_scale.py -> test.py -montage_scale json."""
    cache = write_cache(str(tmp_path / 'cache'), {'Train': ['s1', 's2'], 'Val': ['v1', 'v2'], 'Test': ['t1']},
                        shape=(96, 96, 96))
    cwd = str(tmp_path)
    for name, flags in (('gain', ['-montage_scale_param', 'exp']), ('film', ['-montage_cond', 'film']),
                        ('dec', ['-decoder', 'per_montage'])):
        run([os.path.join(ROOT, 'train.py'), '-root_dir', cache, '-batch_size', '2', '-val_every', '1',
             '-limit_batches', '1', '-num_workers', '0', '-amp', 'none', '-num_epochs', '1',
             '-save_path', f'm/{name}.pth', *COMMON, *flags], cwd)
        out = run([os.path.join(ROOT, 'test.py'), '-root_dir', cache, '-save_path', f'm/{name}.pth', '-results_path',
                   name, '-limit', '2', '-amp', 'none', '-sw_batch_size', '1', '-no_save'], cwd)
        assert flags[1] in out.split('Config:')[1].split('\n')[0]  # variant restored from the checkpoint args
    hist = (tmp_path / 'm' / 'gain_history.csv').read_text().splitlines()
    assert hist[0].endswith('scale_F3F4,scale_C3Fp2') and len(hist[1].split(',')) == 11

    base = [os.path.join(ROOT, 'test.py'), '-root_dir', cache, '-save_path', 'm/gain.pth', '-amp', 'none',
            '-sw_batch_size', '1']
    run(base + ['-split', 'Val', '-results_path', 'gain_val'], cwd)
    res = tmp_path / 'Results' / 'gain_val'
    run([os.path.join(ROOT, 'experiments', 'scripts', 'fit_montage_scale.py'), '--results', str(res), '--cache', cache,
         '--n_boot', '20'], cwd)
    out = run(base + ['-results_path', 'gain_scaled', '-no_save', '-montage_scale', str(res / 'montage_scale.json')],
              cwd)
    assert 'Post-hoc montage scale' in out
