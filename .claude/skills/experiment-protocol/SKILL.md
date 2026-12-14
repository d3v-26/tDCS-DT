---
name: experiment-protocol
description: The required lifecycle for any tDCS-DT experiment - hypothesis, spec, config, smoke tests, multi-seed runs, statistics (subject-level bootstrap CIs, paired tests), Old/Young reporting and comparison with the baseline. Use when designing, approving, running or analysing any experiment or ablation, or before claiming that a change improves the model.
---

# Experiment protocol

The goal is that every claimed improvement is real, reproducible and attributable to a single change.

## 1. Spec (write before any code): `experiments/<NN>-<slug>.md`
```markdown
# <NN>-<slug>
- Hypothesis: <one sentence, mechanistic>
- Change vs baseline: <exactly what differs; ideally one factor>
- Baseline: A legacy (NOTES 10l) | B eq2 | <other exp id>
- Primary metric: <one, e.g. Young-group MAE>; secondary: <list>
- Success criterion: <e.g. paired MAE diff < 0 with 95% CI excluding 0>
- Risks / how it could fool us: <leakage, metric change, different crop, ...>
- Compute: <GPUs × hours × seeds>, partition
- Code changes: <files, new flags (default = old behaviour)>
- Status: proposed | approved | running | done | abandoned
```
The **user approves the spec** before implementation starts.

## 2. Implementation rules
- New behaviour goes behind a CLI flag whose **default reproduces the current behaviour**. Changing a default is a separate, explicit user decision (see NOTES 10m).
- One factor per experiment. Combine winners afterwards in their own experiment.
- Do not change metric definitions inside an experiment (see `tdcs-metrics`).
- Work on a branch `exp/<NN>-<slug>`. Record the commit hash for every job.

## 3. Verification ladder (do not skip steps)
1. CPU unit tests pass (`pytest tests/`, synthetic data).
2. CPU micro-run: `pytest tests -m slow` (synthetic cache, 96³ crop = the minimum for the montage classifier, 1 batch; train → resume → test → report). No NaN, and checkpoint/resume works.
3. GPU smoke test on L4 (`hpg-slurm`): real data, `-limit_batches 40`, 2 epochs, test `-limit 5`.
4. Full run.

## 4. Seeds and statistics
- **At least 3 seeds** (`-seed 0 1 2`) for the candidate **and** the baseline. A single-seed difference is not a result. The existing baselines are single-seed and must be re-run with seeds 1 and 2 before the first comparison.
- Statistical unit = **subject** (both montages of a subject are correlated).
- Per-sample test metrics come from the `Finished Running: <id>_<montage>, MAE: ...` lines in the test log.
- Report:
  - Mean ± std over seeds of each group mean (All/Old/Young).
  - Paired difference candidate − baseline per sample, averaged over seeds, with a **95% subject-level bootstrap CI** (10 000 resamples of subjects).
  - Wilcoxon signed-rank p-value on per-subject paired differences.
  - If several metrics or experiments are compared at once, say so. Do not cherry-pick.
- Model selection uses **val** only. Never pick checkpoints, seeds or hyperparameters on test.

## 5. Decision
- Success criterion met on the primary metric and no secondary metric clearly worse → propose adoption to the user.
- Otherwise record it as negative. Negative results also go into NOTES and `results.csv`.

## 6. Paper comparison caveats
- The paper numbers are single runs at n=88 (with the empty label). Our test set is n=87.
- The paper's ECE is not reproducible (NOTES 8c). Never claim to beat it.
