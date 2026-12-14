"""Results report for tDCS-DT test runs: tables, paired statistics, and figures (CPU only, no model or data needed).

Two kinds of figures:
  * results    - how the models compare (group bars vs the paper, paired per-sample scatter, paired-difference CIs)
  * diagnostics - where the remaining error is, to pick the next experiment (per-subject spread and worst cases,
                  error/bias by true |J| magnitude, peak-|J| error, montage gap, learning curves)
A summary.md with the tables and the numbers behind each diagnostic is written next to the figures.

Inputs per run (several paths separated by commas = seeds of the same model):
  - a Results/<name>/ directory written by test.py (per_sample.csv, binned.csv), or
  - a per_sample.csv file, or
  - a test log (logs/tdcs_test_*.out) - older runs; only the paper metrics, no diagnostics.
Train history: <save_path stem>_history.csv written by train.py, or a train log (*.out).

Example (on HiPerGator, after the test jobs):
  python experiments/scripts/tdcs_report.py --paper --out experiments/00-baseline-seeds/report \\
      --run A=Results/p128_ece_legacy,Results/p128_ece_legacy_s1,Results/p128_ece_legacy_s2 \\
      --run B=Results/p128_ece_eq2,Results/p128_ece_eq2_s1,Results/p128_ece_eq2_s2 \\
      --history A=logs/tdcs_p128_legacy_53532388.out --history B=logs/tdcs_p128_eq2_53532389.out --baseline A
  Old test logs instead of Results dirs:  --run A=logs/tdcs_test_p128_legacy_53650849.out --cache cache
"""
import argparse
import csv
import math
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

METRICS = ['MAE', 'MSE', 'SSIM', 'MSCR', 'ECE_eq2', 'ECE_legacy', 'Accuracy', 'NegFrac']
DIAG = ['MAE_mask', 'p99_label', 'p99_pred', 'p99_relerr', 'hotspot_err_share', 'scale_ratio']
MONTAGE_COLOR = {'F3F4': '#00b894', 'C3Fp2': '#6a4ce2'}  # aqua / violet: distinct from the cohort colours
LOWER_IS_BETTER = {'MAE': True, 'MSE': True, 'SSIM': False, 'MSCR': True, 'ECE_eq2': True, 'MAE_mask': True}
GROUPS = ['All', 'Old', 'Young']
# Paper Tables 1-2 (n=88, single run). Its ECE is not reproducible (NOTES 8c) and is deliberately left out.
PAPER = {'All': {'MAE': 0.03836, 'MSE': 0.02754, 'SSIM': 0.7275},
         'Old': {'MAE': 0.02408, 'MSE': 0.01885, 'SSIM': 0.8208},
         'Young': {'MAE': 0.05401, 'MSE': 0.03706, 'SSIM': 0.6254}}

# Validated categorical slots (dataviz reference palette, light mode) in fixed order; gray = reference/paper.
SERIES = ['#257de0', '#f47230', '#00b894']
GROUP_COLOR = {'Old': '#257de0', 'Young': '#f47230'}
REF_GRAY = '#9c9c9c'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False,
    'savefig.dpi': 160, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})


# ---------------------------------------------------------------------------------------------------------- loading
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _read_csv(path):
    with open(path, newline='') as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


LOG_LINE = re.compile(r'Finished Running: (\S+?), (.*)$')


CACHE_DIR = None  # set by --cache; needed only for test logs (they carry no per-sample cohort)


def _cohort_from_cache(sid):
    if CACHE_DIR is None:
        raise SystemExit('test-log inputs need --cache (cohort is read from the cached T1 shape, as in test.py)')
    shape = np.load(os.path.join(CACHE_DIR, 'Test', f'{sid}_T1.npy'), mmap_mode='r').shape
    return 'Old' if shape[1] == 256 else 'Young'


def _parse_test_log(path):
    rows = []
    for line in open(path):
        m = LOG_LINE.search(line.strip())
        if not m:
            continue
        name, rest = m.groups()
        vals = dict(kv.split(': ') for kv in rest.split(', '))
        sid, montage = name.rsplit('_', 1)
        rows.append({'name': name, 'subject': sid, 'montage': montage, 'group': None,
                     **{k: float(v) for k, v in vals.items()}})
    for r in rows:
        r['group'] = _cohort_from_cache(r['subject'])
    return rows


def load_seed(path):
    """Returns (per_sample rows, binned rows or None) for one seed."""
    if os.path.isdir(path):
        b = os.path.join(path, 'binned.csv')
        return _read_csv(os.path.join(path, 'per_sample.csv')), (_read_csv(b) if os.path.exists(b) else None)
    if path.endswith('.csv'):
        b = os.path.join(os.path.dirname(path), 'binned.csv')
        return _read_csv(path), (_read_csv(b) if os.path.exists(b) else None)
    return _parse_test_log(path), None


TRAIN_ITER = re.compile(r'Epoch (\d+) iter .*\| L1 ([\d.e+-]+) CE ([\d.e+-]+) ECE ([\d.e+-]+) total ([\d.e+-]+)')


def load_history(path):
    """Per-epoch dict lists: epoch, train_L1, val_MAE (NaN where not validated)."""
    if path.endswith('.csv'):
        # last row wins: an epoch is logged twice if a job died between the history write and the checkpoint
        by_epoch = {int(r['epoch']): {'epoch': int(r['epoch']), 'train_L1': r['train_L1'],
                                      'val_MAE': r['val_MAE'] if r['val_MAE'] != '' else math.nan}
                    for r in _read_csv(path)}
        return [by_epoch[e] for e in sorted(by_epoch)]
    l1, val = defaultdict(list), {}
    for line in open(path):
        m = TRAIN_ITER.search(line)
        if m:
            l1[int(m.group(1))].append(float(m.group(2)))
            continue
        m = re.search(r'Epoch \[(\d+)/\d+\] done[^,]*(?:, val MAE: ([\d.e+-]+))?', line)
        if m and m.group(2):
            val[int(m.group(1))] = float(m.group(2))
    epochs = sorted(set(l1) | set(val))
    return [{'epoch': e, 'train_L1': float(np.mean(l1[e])) if l1[e] else math.nan, 'val_MAE': val.get(e, math.nan)}
            for e in epochs]


class Run:
    def __init__(self, name, paths):
        self.name = name
        self.seeds = [load_seed(p) for p in paths]
        self.per_sample = [s[0] for s in self.seeds]
        self.binned = [s[1] for s in self.seeds if s[1] is not None]
        self.history = None

    @property
    def n_seeds(self):
        return len(self.per_sample)

    def metric_keys(self):
        keys = set(self.per_sample[0][0])
        return [k for k in METRICS + DIAG if k in keys]

    def group_means(self, metric):
        """{group: array over seeds of the group mean}."""
        out = {}
        for g in GROUPS:
            vals = [np.mean([r[metric] for r in rows if g == 'All' or r['group'] == g]) for rows in self.per_sample]
            out[g] = np.array(vals)
        return out

    def sample_mean(self, metric):
        """{name: (subject, group, montage, value averaged over seeds)} over samples present in every seed."""
        names = set.intersection(*[{r['name'] for r in rows} for rows in self.per_sample])
        acc = defaultdict(list)
        meta = {}
        for rows in self.per_sample:
            for r in rows:
                if r['name'] in names:
                    acc[r['name']].append(r[metric])
                    meta[r['name']] = (str(r['subject']), r['group'], r['montage'])
        return {n: (*meta[n], float(np.mean(v))) for n, v in acc.items()}


# ------------------------------------------------------------------------------------------------------ statistics
def paired(base, cand, metric, group, n_boot=10000, seed=0):
    """Candidate - baseline, per sample (seed-averaged), CI from a subject-level bootstrap; Wilcoxon on subjects."""
    a, b = base.sample_mean(metric), cand.sample_mean(metric)
    names = [n for n in a if n in b and (group == 'All' or a[n][1] == group)]
    if not names:
        return None
    per_subj = defaultdict(list)
    for n in names:
        per_subj[a[n][0]].append(b[n][3] - a[n][3])
    subj_diff = np.array([np.mean(v) for v in per_subj.values()])
    sample_diff = np.array([b[n][3] - a[n][3] for n in names])
    rng = np.random.default_rng(seed)
    # resample subjects; each draw's statistic = mean over that draw's samples (subjects weighted by #samples)
    sums = np.array([np.sum(v) for v in per_subj.values()])
    counts = np.array([len(v) for v in per_subj.values()])
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(subj_diff).pvalue) if np.any(subj_diff != 0) else 1.0
    except ImportError:
        p = math.nan
    return {'diff': float(sample_diff.mean()), 'lo': float(lo), 'hi': float(hi), 'p': p,
            'n_samples': len(names), 'n_subjects': len(subj_diff),
            'rel': float(sample_diff.mean() / np.mean([a[n][3] for n in names]))}


# --------------------------------------------------------------------------------------------------------- figures
def _save(fig, out, name, made):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    made.append(name)


def fig_group_bars(runs, out, made, with_paper):
    metrics = ['MAE', 'MSE', 'SSIM']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    series = [(r.name, r, SERIES[i]) for i, r in enumerate(runs[:3])]
    if with_paper:
        series.append(('Paper (n=88, 1 run)', None, REF_GRAY))
    w = 0.8 / len(series)
    for ax, m in zip(axes, metrics):
        for j, (label, run, color) in enumerate(series):
            x = np.arange(len(GROUPS)) + (j - (len(series) - 1) / 2) * w
            if run is None:
                y, err = [PAPER[g][m] for g in GROUPS], None
            else:
                gm = run.group_means(m)
                y = [gm[g].mean() for g in GROUPS]
                err = [gm[g].std(ddof=1) if len(gm[g]) > 1 else 0 for g in GROUPS]
            ax.bar(x, y, width=w - 0.02, color=color, label=label, edgecolor='white', linewidth=1)
            if err is not None and any(err):
                ax.errorbar(x, y, yerr=err, fmt='none', ecolor=TEXT, elinewidth=1, capsize=2)
        ax.set_xticks(range(len(GROUPS)), GROUPS)
        ax.set_title(f'{m} ({"lower" if LOWER_IS_BETTER[m] else "higher"} is better)')
        ax.grid(axis='x', visible=False)
        if m == 'SSIM':
            ax.set_ylim(0.5, 1)
    seeds = ', '.join(f'{r.name}: {r.n_seeds} seed(s)' for r in runs[:3])
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle(f'Test metrics by cohort (error bars = SD over seeds; {seeds})', fontsize=10, x=0.01, ha='left', y=1.03)
    _save(fig, out, 'R1_group_bars.png', made)


def fig_paired_scatter(base, cands, out, made, metric='MAE'):
    if not cands:
        return
    fig, axes = plt.subplots(1, len(cands), figsize=(4.2 * len(cands), 4), squeeze=False)
    a = base.sample_mean(metric)
    for ax, c in zip(axes[0], cands):
        b = c.sample_mean(metric)
        names = [n for n in a if n in b]
        hi = max(max(a[n][3] for n in names), max(b[n][3] for n in names)) * 1.05
        ax.plot([0, hi], [0, hi], color=REF_GRAY, lw=1, ls='--', zorder=1)
        for g in ('Old', 'Young'):
            xs = [a[n][3] for n in names if a[n][1] == g]
            ys = [b[n][3] for n in names if a[n][1] == g]
            better = sum(y < x for x, y in zip(xs, ys))
            ax.scatter(xs, ys, s=22, color=GROUP_COLOR[g], edgecolor='white', linewidth=0.8, zorder=2,
                       label=f'{g}: {better}/{len(xs)} improved')
        ax.set_xlim(0, hi), ax.set_ylim(0, hi), ax.set_aspect('equal')
        ax.set_xlabel(f'{base.name} {metric}'), ax.set_ylabel(f'{c.name} {metric}')
        ax.set_title(f'Per-sample {metric}: below diagonal = {c.name} better')
        ax.legend(loc='upper left', fontsize=8)
    _save(fig, out, 'R2_paired_scatter.png', made)


def fig_paired_diff(base, cands, out, made, metrics=('MAE', 'MSE', 'SSIM')):
    rows = []
    for c in cands:
        for m in metrics:
            for g in GROUPS:
                r = paired(base, c, m, g)
                if r:
                    rows.append((c.name, m, g, r))
    if not rows:
        return rows
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics) + 1.5, 0.45 * len(rows) / len(metrics) + 1.5),
                             squeeze=False, sharey=True)
    for k, (ax, m) in enumerate(zip(axes[0], metrics)):
        sub = [r for r in rows if r[1] == m]
        for i, (cn, _, g, r) in enumerate(sub):
            good = (r['hi'] < 0) if LOWER_IS_BETTER[m] else (r['lo'] > 0)
            bad = (r['lo'] > 0) if LOWER_IS_BETTER[m] else (r['hi'] < 0)
            color = SERIES[0] if good else (SERIES[1] if bad else REF_GRAY)
            ax.plot([r['lo'], r['hi']], [i, i], color=color, lw=2, solid_capstyle='round')
            ax.plot(r['diff'], i, 'o', ms=6, color=color, mec='white', mew=1)
        ax.axvline(0, color=TEXT2, lw=1)
        if k == 0:
            ax.set_yticks(range(len(sub)), [f'{cn} vs {base.name} · {g}' for cn, _, g, _ in sub])
            ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-2, 2))
        ax.set_title(f'Δ{m} ({"<0" if LOWER_IS_BETTER[m] else ">0"} = better)')
        ax.grid(axis='y', visible=False)
    fig.suptitle('Paired difference, 95% subject-level bootstrap CI (blue = better, orange = worse, gray = n.s.)',
                 fontsize=10, x=0.01, ha='left', y=1.03)
    _save(fig, out, 'R3_paired_diff_ci.png', made)
    return rows


def fig_subject_spread(run, out, made, metric='MAE', k=5):
    s = run.sample_mean(metric)
    cats = [(g, m) for g in ('Old', 'Young') for m in ('F3F4', 'C3Fp2')]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rng = np.random.default_rng(0)
    for i, (g, m) in enumerate(cats):
        vals = [(n, v[3]) for n, v in s.items() if v[1] == g and v[2] == m]
        if not vals:
            continue
        ys = np.array([v for _, v in vals])
        ax.boxplot([ys], positions=[i], widths=0.5, showfliers=False, medianprops={'color': TEXT},
                   boxprops={'color': TEXT2}, whiskerprops={'color': TEXT2}, capprops={'color': TEXT2})
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(ys)), ys, s=14, color=GROUP_COLOR[g], alpha=0.8,
                   edgecolor='white', linewidth=0.5, zorder=3)
    worst = sorted(s.items(), key=lambda kv: -kv[1][3])[:k]
    stacked = defaultdict(int)
    for n, v in worst:  # labels to the right of the box, stacked downward per category so they never overlap
        i = cats.index((v[1], v[2]))
        ax.annotate(v[0], (i + 0.18, v[3]), xytext=(14, -10 * stacked[i]), textcoords='offset points', fontsize=7,
                    color=TEXT2, va='center', arrowprops={'arrowstyle': '-', 'color': GRID, 'lw': 0.8})
        stacked[i] += 1
    ax.set_xticks(range(len(cats)), [f'{g}\n{m}' for g, m in cats])
    ax.set_ylabel(f'{metric} (seed mean)')
    ax.set_title(f'{run.name}: per-sample {metric} by cohort and montage (worst {k} labelled)')
    ax.grid(axis='x', visible=False)
    _save(fig, out, 'D1_subject_spread.png', made)
    return worst


def _agg_bins(run):
    """Count-weighted MAE/bias and absolute-error share per true-|J| bin and group, pooled over samples and seeds."""
    acc = defaultdict(lambda: np.zeros(3))  # (group, bin) -> [count, abs_sum, bias_sum]
    edges = {}
    for rows in run.binned:
        for r in rows:
            if not r['count']:
                continue
            b = int(r['bin'])
            edges[b] = (r['lo'], r['hi'])
            for g in ('All', r['group']):
                acc[(g, b)] += [r['count'], r['count'] * r['MAE'], r['count'] * r['bias']]
    return acc, edges


def fig_error_by_magnitude(run, out, made):
    if not run.binned:
        return None
    acc, edges = _agg_bins(run)
    bins = sorted(edges)
    labels = ['background' if edges[b][1] <= 1e-6 else f'{edges[b][0] if edges[b][0] > 1e-6 else 0:g}–{edges[b][1]:g}'
              for b in bins]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    w = 0.38
    share = {}
    for j, g in enumerate(('Old', 'Young')):
        cnt = np.array([acc[(g, b)][0] for b in bins])
        mae = np.array([acc[(g, b)][1] for b in bins]) / np.maximum(cnt, 1)
        bias = np.array([acc[(g, b)][2] for b in bins]) / np.maximum(cnt, 1)
        share[g] = np.array([acc[(g, b)][1] for b in bins]) / max(sum(acc[(g, b)][1] for b in bins), 1e-12)
        x = np.arange(len(bins)) + (j - 0.5) * w
        kw = dict(width=w - 0.02, color=GROUP_COLOR[g], label=g, edgecolor='white', linewidth=1)
        axes[0].bar(x, mae, **kw)
        axes[1].bar(x, bias, **kw)
        axes[2].bar(x, share[g] * 100, **kw)
    axes[1].axhline(0, color=TEXT2, lw=1)
    titles = ['MAE within bin', 'Mean bias (pred − true): <0 = under-predicts', 'Share of total |error| (%)']
    for ax, t in zip(axes, titles):
        ax.set_xticks(range(len(bins)), labels, rotation=30, ha='right')
        ax.set_title(t)
        ax.set_xlabel('true |J| bin')
        ax.grid(axis='x', visible=False)
    axes[0].legend()
    fig.suptitle(f'{run.name}: where the error is, by true field magnitude', fontsize=10, x=0.01, ha='left', y=1.03)
    _save(fig, out, 'D2_error_by_magnitude.png', made)
    acc_all = {b: acc[('All', b)] for b in bins}
    return {'labels': labels, 'share': share, 'bias': {b: acc_all[b][2] / max(acc_all[b][0], 1) for b in bins},
            'bins': bins}


def fig_peak(run, out, made):
    if 'p99_relerr' not in run.per_sample[0][0]:
        return None
    s = run.sample_mean('p99_relerr')
    fig, ax = plt.subplots(figsize=(6, 3.4))
    res = {}
    for j, g in enumerate(('Old', 'Young')):
        ys = np.array([v[3] for v in s.values() if v[1] == g]) * 100
        res[g] = ys
        ax.boxplot([ys], positions=[j], widths=0.5, showfliers=False, medianprops={'color': TEXT})
        ax.scatter(j + np.random.default_rng(j).uniform(-0.15, 0.15, len(ys)), ys, s=14, color=GROUP_COLOR[g],
                   edgecolor='white', linewidth=0.5, zorder=3)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks([0, 1], ['Old', 'Young'])
    ax.set_ylabel('relative error of p99 |J| (%)')
    ax.set_title(f'{run.name}: peak field (99th percentile in head) error; <0 = under-estimated')
    ax.grid(axis='x', visible=False)
    _save(fig, out, 'D3_peak_field_error.png', made)
    return res


def fig_montage_amplitude(run, out, made):
    """D5: montage amplitude conflict. Left: sum(pred)/sum(label) per sample by montage x cohort (1 = right
    amplitude). Right: mean bias per true-|J| bin by montage. Opposite signs between montages = a shared model
    compromising on amplitude (experiments 01-04)."""
    if 'scale_ratio' not in run.per_sample[0][0]:
        return None
    s = run.sample_mean('scale_ratio')
    fig, axes = plt.subplots(1, 2 if run.binned else 1, figsize=(11 if run.binned else 6, 3.6), squeeze=False)
    ax = axes[0, 0]
    cats = [(g, m) for g in ('Old', 'Young') for m in ('F3F4', 'C3Fp2')]
    res = {}
    rng = np.random.default_rng(0)
    for i, (g, m) in enumerate(cats):
        ys = np.array([v[3] for v in s.values() if v[1] == g and v[2] == m])
        if not len(ys):
            continue
        res[(g, m)] = ys
        ax.boxplot([ys], positions=[i], widths=0.5, showfliers=False, medianprops={'color': TEXT},
                   boxprops={'color': TEXT2}, whiskerprops={'color': TEXT2}, capprops={'color': TEXT2})
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(ys)), ys, s=14, color=MONTAGE_COLOR[m], edgecolor='white',
                   linewidth=0.5, zorder=3)
    ax.axhline(1, color=TEXT2, lw=1)
    ax.set_xticks(range(len(cats)), [f'{g}\n{m}' for g, m in cats])
    ax.set_ylabel('sum(pred) / sum(true) in head')
    ax.set_title('Amplitude per sample: >1 over-, <1 under-predicts')
    ax.grid(axis='x', visible=False)
    bias_by_m = {}
    if run.binned:
        acc, edges = defaultdict(lambda: np.zeros(2)), {}
        for rows in run.binned:
            for r in rows:
                if r['count']:
                    edges[int(r['bin'])] = (r['lo'], r['hi'])
                    acc[(r['montage'], int(r['bin']))] += [r['count'], r['count'] * r['bias']]
        bins = [b for b in sorted(edges) if edges[b][1] > 1e-6]  # head voxels only
        ax = axes[0, 1]
        w = 0.38
        for j, m in enumerate(('F3F4', 'C3Fp2')):
            y = np.array([acc[(m, b)][1] / max(acc[(m, b)][0], 1) for b in bins])
            bias_by_m[m] = y
            ax.bar(np.arange(len(bins)) + (j - 0.5) * w, y, width=w - 0.02, color=MONTAGE_COLOR[m], label=m,
                   edgecolor='white', linewidth=1)
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(range(len(bins)), [f'{edges[b][0] if edges[b][0] > 1e-6 else 0:g}–{edges[b][1]:g}' for b in bins],
                      rotation=30, ha='right')
        ax.set_xlabel('true |J| bin')
        ax.set_title('Mean bias (pred − true) by montage')
        ax.grid(axis='x', visible=False)
        ax.legend()
    fig.suptitle(f'{run.name}: montage amplitude conflict', fontsize=10, x=0.01, ha='left', y=1.03)
    _save(fig, out, 'D5_montage_amplitude.png', made)
    return {'ratio': {m: float(np.median(np.concatenate([v for (g, mm), v in res.items() if mm == m])))
                      for m in ('F3F4', 'C3Fp2') if any(mm == m for _, mm in res)}}


def fig_learning_curves(runs, out, made):
    with_hist = [r for r in runs if r.history]
    if not with_hist:
        return {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    info = {}
    for i, r in enumerate(with_hist[:3]):
        h = r.history
        e = np.array([x['epoch'] for x in h])
        tl = np.array([x['train_L1'] for x in h], float)
        vm = np.array([x['val_MAE'] for x in h], float)
        ok = ~np.isnan(vm)
        axes[0].plot(e, tl, color=SERIES[i], lw=2, label=r.name)
        axes[1].plot(e[ok], vm[ok], color=SERIES[i], lw=2, label=r.name)
        if ok.sum() >= 4:
            best = int(e[ok][np.argmin(vm[ok])])
            axes[1].plot(best, np.nanmin(vm), 'o', ms=8, color=SERIES[i], mec='white', mew=2)
            last = vm[ok][-max(2, ok.sum() // 5):]
            info[r.name] = {'best_epoch': best, 'last_epoch': int(e[-1]), 'best_val': float(np.nanmin(vm)),
                            'tail_slope': float(np.polyfit(np.arange(len(last)), last, 1)[0])}
    axes[0].set_title('Train L1 (epoch mean of logged windows)')
    axes[1].set_title('Val MAE (full volume); dot = best checkpoint')
    for ax in axes:
        ax.set_xlabel('epoch')
        if len(with_hist) > 1:  # one series needs no legend (named in the figure title)
            ax.legend()
    if len(with_hist) == 1:
        fig.suptitle(with_hist[0].name, fontsize=10, x=0.01, ha='left', y=1.03)
    _save(fig, out, 'D4_learning_curves.png', made)
    return info


# --------------------------------------------------------------------------------------------------------- summary
def _fmt(x, d=5):
    return '–' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def write_summary(out, runs, base, paired_rows, worst, mag, peak, curves, made, with_paper, amp=None):
    L = ['# tDCS-DT results report', '',
         'Generated by `experiments/scripts/tdcs_report.py`. Test n=87 (Old 45 / Young 42) unless stated. '
         'Mean ± SD over seeds of each group mean.', '']
    keys = [k for k in METRICS if k in runs[0].metric_keys()] + [k for k in DIAG if k in runs[0].metric_keys()]
    for g in GROUPS:
        L += [f'## {g}', '', '| Run | seeds | n | ' + ' | '.join(keys) + ' |', '|---|---|---|' + '---|' * len(keys)]
        for r in runs:
            n = sum(1 for x in r.per_sample[0] if g == 'All' or x['group'] == g)
            cells = []
            for k in keys:
                gm = r.group_means(k)[g]
                cells.append(_fmt(gm.mean()) + (f' ± {gm.std(ddof=1):.5f}' if len(gm) > 1 else ''))
            L.append(f'| {r.name} | {r.n_seeds} | {n} | ' + ' | '.join(cells) + ' |')
        if with_paper:
            L.append('| Paper (n=88) | 1 | 88 | ' + ' | '.join(_fmt(PAPER[g].get(k)) for k in keys) + ' |')
        L.append('')
    if paired_rows:
        L += [f'## Paired comparison vs {base.name}', '',
              'Candidate − baseline per sample (seed means); 95% CI = subject-level bootstrap (10k); '
              'p = Wilcoxon signed-rank on per-subject differences. Several metrics/groups are tested: read p-values '
              'as descriptive, not confirmatory.', '',
              '| Candidate | Metric | Group | Δ | rel. Δ | 95% CI | p | subjects |', '|---|---|---|---|---|---|---|---|']
        for cn, m, g, r in paired_rows:
            L.append(f"| {cn} | {m} | {g} | {r['diff']:+.5f} | {100 * r['rel']:+.1f}% | "
                     f"[{r['lo']:+.5f}, {r['hi']:+.5f}] | {_fmt(r['p'], 4)} | {r['n_subjects']} |")
        L.append('')

    # Diagnostics -> next steps. Numbers first; the suggestion is a hypothesis to test, not a conclusion.
    best = min(runs, key=lambda r: r.group_means('MAE')['All'].mean())
    L += ['## Diagnostics: where to improve next', '', f'Based on the run with the lowest MAE ({best.name}).', '']
    gm = best.group_means('MAE')
    ratio = gm['Young'].mean() / gm['Old'].mean()
    ssim = best.group_means('SSIM')
    L.append(f"- **Cohort gap.** Young (HCP) MAE is {ratio:.2f}× Old ({gm['Young'].mean():.5f} vs "
             f"{gm['Old'].mean():.5f}); SSIM {ssim['Young'].mean():.3f} vs {ssim['Old'].mean():.3f}. "
             'A large gap points to scanner/cohort shift: try intensity harmonization, stronger intensity '
             'augmentation, or cohort-balanced sampling.')
    s = best.sample_mean('MAE')
    mont = {m: np.mean([v[3] for v in s.values() if v[2] == m]) for m in ('F3F4', 'C3Fp2')}
    L.append(f"- **Montage gap.** MAE F3-F4 {mont['F3F4']:.5f} vs C3-Fp2 {mont['C3Fp2']:.5f}. "
             'A consistently worse montage suggests montage-specific augmentation or stronger conditioning (FiLM).')
    if worst:
        L.append('- **Worst samples** (check data quality / segmentation first): ' +
                 ', '.join(f'{n} ({v[3]:.4f})' for n, v in worst) + '.')
    if mag:
        sh = mag['share']
        bg = {g: 100 * sh[g][0] for g in sh}
        top = {g: 100 * sh[g][-2:].sum() for g in sh}
        L.append(f"- **Error budget by magnitude.** Background (label ≈ 0) holds {bg['Old']:.0f}% (Old) / "
                 f"{bg['Young']:.0f}% (Young) of the total |error|; the two highest-|J| bins hold "
                 f"{top['Old']:.0f}% / {top['Young']:.0f}%. Large background share → a head mask or "
                 'background penalty; large high-|J| share → magnitude-weighted or gradient/physics losses.')
        neg = [mag['labels'][i] for i, b in enumerate(mag['bins']) if mag['bias'][b] < 0 and i > 0]
        if neg:
            L.append(f"- **Bias.** Under-prediction (mean bias < 0) in true-|J| bins {', '.join(neg)}: the model "
                     'shrinks strong fields toward the mean, typical of L1 regression. Candidate: '
                     'magnitude-weighted L1, or per-bin calibration (ECE_eq2) at higher weight.')
    if peak:
        L.append('- **Peak field.** Median relative error of p99 |J|: ' +
                 ', '.join(f'{g} {np.median(v):+.1f}%' for g, v in peak.items()) +
                 '. p99 |J| is the dose quantity tDCS studies report; a systematic offset matters more clinically '
                 'than a small whole-volume MAE gain.')
    if amp and len(amp['ratio']) == 2:
        rf, rc = amp['ratio']['F3F4'], amp['ratio']['C3Fp2']
        L.append(f'- **Montage amplitude.** Median sum(pred)/sum(true): F3-F4 {rf:.3f}, C3-Fp2 {rc:.3f}. Ratios on '
                 'opposite sides of 1 mean the shared network compromises on amplitude; test a per-montage scale '
                 '(experiments 01/02) before larger per-montage capacity (03/04).')
    for name, c in curves.items():
        verdict = ('still improving at the end → more epochs / longer schedule may help'
                   if c['tail_slope'] < 0 and c['best_epoch'] > 0.85 * c['last_epoch']
                   else 'flat or rising at the end → capacity, data or loss changes, not more epochs')
        L.append(f"- **Training ({name}).** Best val MAE {c['best_val']:.5f} at epoch {c['best_epoch']} of "
                 f"{c['last_epoch']}; {verdict}.")
    L += ['', '## Figures', ''] + [f'- `{m}`' for m in made] + [
        '', 'R* = results (how the models compare); D* = diagnostics (where the error is).']
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', required=True, help='NAME=path[,path...] (one path per seed)')
    p.add_argument('--history', action='append', default=[], help='NAME=train_history.csv or train log')
    p.add_argument('--baseline', default=None, help='run NAME used as baseline (default: first --run)')
    p.add_argument('--paper', action='store_true', help='add the paper numbers (Tables 1-2) to the bar chart')
    p.add_argument('--cache', default=None, help='cache dir (only needed when a run is given as a test log)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    global CACHE_DIR
    CACHE_DIR = a.cache

    runs = []
    for spec in a.run:
        name, paths = spec.split('=', 1)
        runs.append(Run(name, paths.split(',')))
    by_name = {r.name: r for r in runs}
    for spec in a.history:
        name, path = spec.split('=', 1)
        by_name[name].history = load_history(path)
    base = by_name[a.baseline] if a.baseline else runs[0]
    cands = [r for r in runs if r is not base]
    os.makedirs(a.out, exist_ok=True)

    made = []
    fig_group_bars(runs, a.out, made, a.paper)
    fig_paired_scatter(base, cands[:3], a.out, made)
    paired_rows = fig_paired_diff(base, cands, a.out, made) or []
    best = min(runs, key=lambda r: r.group_means('MAE')['All'].mean())
    worst = fig_subject_spread(best, a.out, made)
    mag = fig_error_by_magnitude(best, a.out, made)
    peak = fig_peak(best, a.out, made)
    amp = fig_montage_amplitude(best, a.out, made)
    curves = fig_learning_curves(runs, a.out, made)
    write_summary(a.out, runs, base, paired_rows, worst, mag, peak, curves, made, a.paper, amp)
    print(f'Wrote {len(made)} figures and summary.md to {a.out}')


if __name__ == '__main__':
    main()
