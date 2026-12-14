# tDCS-DT: working rules for Claude

Deep-learning surrogate for tDCS E-field maps from T1 MRI (SwinUNETR + EfficientNet montage classifier).
History, decisions and all results: `NOTES_training.md`. Read §10l–10m for the current baseline and defaults.

## Layout
- `preprocess.py` (NIfTI → `.npy` cache), `utils.py` (dataset, model, losses/metrics), `train.py`, `test.py`, `slurm/*.sbatch`.
- `train_old.py`: the original pre-rework script, kept for reference only.
- `configs/*.yaml`: run configs (`-config`, explicit flags win). `tests/`: `pytest` (fast, CPU) and `pytest -m slow`
  (e2e micro-run, ~3 min). Local crops ≥ 96³ (classifier limit); never 128³+ or real training on the Mac.
- `proposals/`: method ideas. `experiments/`: specs, `results.csv` registry, per-experiment analysis;
  `experiments/scripts/tdcs_report.py` (tables, stats, R*/D* figures) and `slice_panels.py`, run via `slurm/analyze.sbatch`.
- Every experiment report has R* figures (results: what improved) and D* figures (diagnostics: where the error is,
  so the next experiment can be chosen).
- `Results/` (capital, git-ignored): test.py outputs (prediction NIfTIs, per_sample.csv, binned.csv, summary.json).
- Data and GPUs are on HiPerGator only. This Mac copy is for code and CPU tests on synthetic data.

## Skills (`.claude/skills/`)
`tdcs-data-contract`, `tdcs-metrics`, `experiment-protocol`, `hpg-slurm`, `notes-log`.

## Agent pipeline (`.claude/agents/`): the main session orchestrates
```
methods-researcher → experiment-designer → [USER approves spec] → implementer → verifier
   → hpc-runner (plan) → [USER approves sbatch] → hpc-runner (submit/monitor) → analyst → [USER decides adoption]
```
| Agent | Writes | Never |
|---|---|---|
| methods-researcher | `proposals/` | code |
| experiment-designer | `experiments/NN-*.md` | code |
| implementer | code + `tests/` on branch `exp/*` or `chore/*` | push, submit jobs |
| verifier | nothing (scratch only) | edit tracked files |
| hpc-runner | sbatch plan, fetched logs | submit without approval |
| analyst | `experiments/`, NOTES | code |

## User gates (always ask)
- Approving an experiment spec, and any change of defaults or metric definitions.
- Every `sbatch` submission (show GPU-hours), and any new ROAST data generation.
- `git push`, merging to `main`, deleting files.

## Standing rules
- New behaviour goes behind flags whose defaults keep current results. One factor per experiment. At least 3 seeds and subject-level CIs before claiming a gain.
- Test n=87 (Old 45 / Young 42). Metrics in fp32. The paper's ECE is not reproducible; never claim to beat it.
- No compute on HiPerGator login nodes.
- GPUs: train on **multiple L4s** (`slurm/train_l4.sbatch`, ≤3 per node, 24 GB each) or the **RTX PRO 6000s**
  (`hpg-rtx6000`, 96 GB, `train128.sbatch` / `train.sbatch`). Not B200. All arms of one comparison use the same GPU
  setup. Details and sources: `.claude/skills/hpg-slurm`.
- Record every job and decision in `NOTES_training.md` + `experiments/results.csv`.
