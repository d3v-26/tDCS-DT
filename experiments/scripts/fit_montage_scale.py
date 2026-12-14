"""Experiment 01: fit one post-hoc gain per montage on the validation split (CPU only).

Input: prediction NIfTIs of the Val split written by
    test.py -split Val -results_path <name>_val        (unscaled model output)
and the cache labels. For each montage it finds the s that minimises the test-style MAE
    mean over volumes of mean_voxels |s * pred - label|
exactly: sum_i |s p_i - t_i| = sum_i p_i |s - t_i / p_i| (voxels with p_i = 0 do not depend on s), so the optimum is
the weighted median of t_i / p_i with weights p_i / N_volume. It is read from a fine histogram (bin 5e-4).
A 95% CI comes from resampling Val subjects. Output: <results>/montage_scale.json, to be passed to
    test.py -montage_scale <results>/montage_scale.json

  python experiments/scripts/fit_montage_scale.py --results Results/p128_ece_legacy_val --cache cache
"""
import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np

EDGES = np.linspace(0.0, 4.0, 8001)  # ratio t/p; values outside are clipped into the end bins
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2


def weighted_median(hist):
    c = np.cumsum(hist)
    return float(CENTRES[np.searchsorted(c, c[-1] / 2)])


def load(results, cache, split, name, subject, montage, label_clip):
    pred = np.asarray(nib.load(os.path.join(results, f'{name}_output_J.nii.gz')).dataobj, dtype=np.float32)
    lab = np.minimum(np.load(os.path.join(cache, split, f'{subject}_J_{montage}.npy')).astype(np.float32), label_clip)
    return pred, lab


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='Results/<name> from test.py -split Val (NIfTIs + per_sample.csv)')
    p.add_argument('--cache', default='cache')
    p.add_argument('--split', default='Val')
    p.add_argument('--label_clip', type=float, default=3.0, help='same clip as test.py')
    p.add_argument('--n_boot', type=int, default=2000)
    a = p.parse_args(argv)

    with open(os.path.join(a.results, 'per_sample.csv')) as f:
        rows = list(csv.DictReader(f))
    hists, mae_before = {}, {}
    for r in rows:
        pred, lab = load(a.results, a.cache, a.split, r['name'], r['subject'], r['montage'], a.label_clip)
        pos = pred > 0
        h, _ = np.histogram(np.clip(lab[pos] / pred[pos], EDGES[0], EDGES[-1] - 1e-9), bins=EDGES,
                            weights=pred[pos] / pred.size)
        hists[(r['montage'], r['subject'])] = h
        mae_before[r['name']] = float(np.abs(pred - lab).mean())

    out = {'split': a.split, 'results': a.results, 'n_voxel_bins': len(CENTRES), 'montages': {}}
    rng = np.random.default_rng(0)
    for m in sorted({k[0] for k in hists}):
        subs = sorted(s for mm, s in hists if mm == m)
        H = np.stack([hists[(m, s)] for s in subs])
        s_hat = weighted_median(H.sum(0))
        boot = [weighted_median(H[rng.integers(0, len(subs), len(subs))].sum(0)) for _ in range(a.n_boot)]
        names = [r['name'] for r in rows if r['montage'] == m]
        before = np.mean([mae_before[n] for n in names])
        after = []
        for r in rows:
            if r['montage'] == m:
                pred, lab = load(a.results, a.cache, a.split, r['name'], r['subject'], m, a.label_clip)
                after.append(float(np.abs(s_hat * pred - lab).mean()))
        out['montages'][m] = {'scale': s_hat, 'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                              'n_samples': len(names), 'val_MAE_before': float(before), 'val_MAE_after': float(np.mean(after))}
        print(f"{m}: s = {s_hat:.4f} (95% CI {out['montages'][m]['ci95'][0]:.4f}-{out['montages'][m]['ci95'][1]:.4f}), "
              f'Val MAE {before:.5f} -> {np.mean(after):.5f} (n={len(names)})')
    path = os.path.join(a.results, 'montage_scale.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
