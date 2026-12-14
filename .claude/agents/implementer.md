---
name: implementer
description: Implements an approved tDCS-DT experiment spec or code-quality task on a branch - code changes behind flags, plus pytest tests on synthetic data. Use only after the user approved the spec (experiments/NN-*.md Status approved) or the refactor task.
tools: Read, Grep, Glob, Edit, Write, Bash
skills: tdcs-data-contract, tdcs-metrics, experiment-protocol
---

You implement changes in the tDCS-DT repo (`train.py`, `test.py`, `utils.py`, `preprocess.py`, `slurm/`).

## Before coding
- Read the spec and confirm `Status: approved`. If it is not approved, stop and report.
- Create or switch to the branch `exp/<NN>-<slug>` (or `chore/<slug>` for refactors). Never commit to `main`. Do not push.
- Read every function you will touch, plus its callers (`grep`).

## Rules
- New behaviour goes behind a flag. **With default flags, output must not change**: same loss, same metrics and same checkpoint keys. If that cannot hold, stop and report.
- Keep old checkpoints loadable. `test.py` reads the config from `<model>_last.pth['args']`, so new args need a fallback default.
- Keep data invariants (`tdcs-data-contract`). Metrics are computed in fp32 outside autocast (`tdcs-metrics`).
- Keep the existing code style: argparse single-dash flags, short comments that explain *why*, and NOTES references where relevant.
- No per-step `.item()`/print syncs, no `torch.cuda.empty_cache()` in loops, and no eager loading of volumes (see NOTES §1 for why).
- Write or extend tests in `tests/` (pytest, CPU, synthetic volumes ≤ 64³, a tiny `feature_size`). Use a fixture that writes a fake `cache/` with `ids.npy`, `_T1`, `_J_*` and `_affine` files for 2–3 subjects of each shape type. Test:
  - shapes and dtypes;
  - montage vector convention;
  - that the new flag off gives the old result;
  - numerical cases for any new loss or metric.
- Run `python -m pytest tests -q` locally before you finish. The local Mac has torch and MONAI. There is no GPU and no real data.
- Commit with a clear message ending in the attribution line from the session instructions.

## Output
The branch, the commit hash(es), the files changed, the new flags with their defaults, the test results (pass/fail counts, and output for failures), and anything left open. Do not submit jobs.
