"""Qualitative figure: T1, ROAST target, prediction and |error| for the best / median / worst test samples per cohort.

Needs the cache (T1 + labels) and the prediction NIfTIs that test.py saves (run test.py without -no_save), so it
runs on HiPerGator (CPU job, e.g. slurm/analyze.sbatch).

  python experiments/scripts/slice_panels.py --results Results/p128_ece_legacy --cache cache \\
      --out experiments/00-baseline-seeds/report
"""
import argparse
import csv
import os

import nibabel as nib
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TEXT, TEXT2 = '#191919', '#666666'


def pick(rows, metric='MAE'):
    """Best, median and worst sample by metric for each cohort."""
    out = []
    for g in ('Old', 'Young'):
        sub = sorted((r for r in rows if r['group'] == g), key=lambda r: float(r[metric]))
        if sub:
            out += [(g, 'best', sub[0]), (g, 'median', sub[len(sub) // 2]), (g, 'worst', sub[-1])]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True, help='Results/<name> dir with per_sample.csv and *_output_J.nii.gz')
    p.add_argument('--cache', default='cache')
    p.add_argument('--label_clip', type=float, default=3.0, help='same clip as test.py')
    p.add_argument('--out', required=True)
    p.add_argument('--name', default=None, help='figure title (default: results dir name)')
    a = p.parse_args(argv)

    with open(os.path.join(a.results, 'per_sample.csv')) as f:
        rows = list(csv.DictReader(f))
    picks = pick(rows)
    fig, axes = plt.subplots(len(picks), 4, figsize=(9.5, 2.4 * len(picks)), squeeze=False)
    for i, (g, kind, r) in enumerate(picks):
        sid, montage = r['subject'], r['montage']
        t1 = np.load(os.path.join(a.cache, 'Test', f'{sid}_T1.npy'), mmap_mode='r')
        lab = np.minimum(np.load(os.path.join(a.cache, 'Test', f'{sid}_J_{montage}.npy'), mmap_mode='r'), a.label_clip)
        pred = np.asarray(nib.load(os.path.join(a.results, f"{r['name']}_output_J.nii.gz")).dataobj, dtype=np.float32)
        z = int(np.argmax(lab.max(axis=(0, 1))))  # axial slice through the strongest field
        sl = lambda v: np.rot90(np.asarray(v[:, :, z], dtype=np.float32))  # noqa: E731
        vmax = float(np.percentile(lab[lab > 1e-6], 99.5)) if (lab > 1e-6).any() else 1.0
        err = np.abs(sl(pred) - sl(lab))
        panels = [(sl(t1), 'gray', 0, 1, 'T1'), (sl(lab), 'Blues', 0, vmax, f'ROAST |J| ({montage})'),
                  (sl(pred), 'Blues', 0, vmax, 'Prediction'), (err, 'Oranges', 0, vmax / 2, '|error|')]
        for j, (img, cmap, lo, hi, title) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0 or j > 0:
                ax.set_title(title, fontsize=8, color=TEXT)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)  # every panel gets a slot so columns align
            cb.ax.tick_params(labelsize=6, colors=TEXT2)
            cb.outline.set_visible(False)
            if j in (0, 1):  # T1 needs no scale; the ROAST target shares the prediction's scale
                cb.ax.set_visible(False)
        axes[i, 0].set_ylabel(f"{g} · {kind}\n{sid}\nMAE {float(r['MAE']):.4f}", fontsize=8, color=TEXT,
                              rotation=0, ha='right', va='center')
    fig.suptitle(f'{a.name or os.path.basename(os.path.normpath(a.results))}: best / median / worst test samples '
                 '(axial slice through peak |J|)', fontsize=10, x=0.01, ha='left', y=1.0)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'R4_slice_panels.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
