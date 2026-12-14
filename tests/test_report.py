import csv
import os
import sys

import numpy as np
import pytest

pytest.importorskip('matplotlib')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments', 'scripts'))
import tdcs_report  # noqa: E402
from utils import LABEL_BIN_EDGES  # noqa: E402


def _fake_results(d, shift, seed):
    """Per-sample + binned CSVs like test.py writes; candidate = baseline MAE + shift."""
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, bins = [], []
    for i in range(20):
        group = 'Old' if i < 10 else 'Young'
        for m in ('F3F4', 'C3Fp2'):
            base = 0.02 if group == 'Old' else 0.04
            mae = base + 0.002 * ((i * 7) % 5) + shift + rng.normal(0, 1e-4)
            rows.append({'name': f's{i}_{m}', 'subject': f's{i}', 'montage': m, 'group': group, 'MAE': mae,
                         'MSE': mae * 0.8, 'SSIM': 0.9 - mae, 'MSCR': mae, 'ECE_eq2': mae / 2, 'ECE_legacy': mae * 9,
                         'Accuracy': 100.0, 'NegFrac': 0.0, 'MAE_mask': mae * 2, 'p99_label': 1.0,
                         'p99_pred': 0.9, 'p99_relerr': -0.1, 'hotspot_err_share': 0.1,
                         'scale_ratio': 1.05 if m == 'F3F4' else 0.95})
            for b in range(len(LABEL_BIN_EDGES) - 1):
                bins.append({'name': f's{i}_{m}', 'subject': f's{i}', 'montage': m, 'group': group, 'bin': b,
                             'lo': LABEL_BIN_EDGES[b], 'hi': LABEL_BIN_EDGES[b + 1], 'count': 1000 // (b + 1),
                             'MAE': 0.01 * (b + 1), 'bias': -0.005 * b})
    for name, data in (('per_sample.csv', rows), ('binned.csv', bins)):
        with open(os.path.join(d, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    return d


def test_report_end_to_end(tmp_path):
    a = [_fake_results(str(tmp_path / f'a{s}'), 0.0, s) for s in range(3)]
    b = [_fake_results(str(tmp_path / f'b{s}'), -0.003, 10 + s) for s in range(3)]
    hist = tmp_path / 'h.csv'
    hist.write_text('epoch,train_L1,train_CE,train_ECE,train_total,train_out_pos,val_MAE,lr,epoch_time_s\n' +
                    ''.join(f'{e},{0.1 / e},0,0,0,0.6,{"" if e % 2 else 0.05 / e},1e-4,10\n' for e in range(1, 21)))
    out = tmp_path / 'report'
    tdcs_report.main(['--run', 'A=' + ','.join(a), '--run', 'B=' + ','.join(b), '--baseline', 'A', '--paper',
                      '--history', f'A={hist}', '--out', str(out)])
    figs = {'R1_group_bars.png', 'R2_paired_scatter.png', 'R3_paired_diff_ci.png', 'D1_subject_spread.png',
            'D2_error_by_magnitude.png', 'D3_peak_field_error.png', 'D4_learning_curves.png',
            'D5_montage_amplitude.png'}
    assert figs <= set(os.listdir(out))
    md = (out / 'summary.md').read_text()
    assert 'Paired comparison vs A' in md and 'Diagnostics: where to improve next' in md
    assert 'F3-F4 1.050, C3-Fp2 0.950' in md


def test_paired_ci_detects_shift(tmp_path):
    a = tdcs_report.Run('A', [_fake_results(str(tmp_path / 'a'), 0.0, 0)])
    b = tdcs_report.Run('B', [_fake_results(str(tmp_path / 'b'), -0.003, 1)])
    r = tdcs_report.paired(a, b, 'MAE', 'All')
    assert r['hi'] < 0 and r['diff'] == pytest.approx(-0.003, abs=2e-4) and r['n_subjects'] == 20
    r0 = tdcs_report.paired(a, a, 'MAE', 'Old')
    assert r0['diff'] == 0 and r0['lo'] == 0 == r0['hi']


def test_history_from_train_log(tmp_path):
    log = tmp_path / 'train.out'
    log.write_text('Epoch 1 iter 20/353 (global 20) | L1 0.1000 CE 0.6 ECE 0.7 total 1.0 | out>0 0.5 | lr 1e-4 | x\n'
                   'Epoch [1/120] done in 150s\n'
                   'Epoch 2 iter 20/353 (global 373) | L1 0.0800 CE 0.6 ECE 0.7 total 1.0 | out>0 0.5 | lr 1e-4 | x\n'
                   'Epoch [2/120] done in 150s, val MAE: 0.04000 (40s) -> saved best\n')
    h = tdcs_report.load_history(str(log))
    assert [x['epoch'] for x in h] == [1, 2] and h[1]['val_MAE'] == 0.04 and np.isnan(h[0]['val_MAE'])
