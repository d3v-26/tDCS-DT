# Experiments

Each spec follows `.claude/skills/experiment-protocol`: one changed factor, defaults unchanged, 3 seeds, paired
subject-level CIs vs baseline A. Specs need user approval before code is written and before any sbatch.

| # | Spec | Question | GPU-h | Depends on | Status |
|---|---|---|---|---|---|
| 00 | `00-baseline-seeds.md` | Seed noise of baselines A/B | ~23 | – | proposed |
| 01 | `01-posthoc-montage-scale.md` | Is the montage conflict mostly amplitude? (no training) | ~1.5 | seed 0 now; seeds 1–2 after 00 | proposed |
| 02 | `02-montage-output-scale.md` | Learned per-montage gain (2 params) | ~17 | 00 for comparison | proposed |
| 03 | `03-film-decoder.md` | Montage FiLM in every decoder level (+4.5k params) | ~17 | 00 for comparison | proposed |
| 04 | `04-per-montage-decoder.md` | Separate decoder per montage (+4.9M params) | ~18 | 00 for comparison | proposed |

**Target to reproduce or beat** (external single run, per-montage decoders, code not used; test n=87):
All MAE 0.02885 / SSIM 0.8313; Old 0.01783 / 0.9048; Young 0.04066 / 0.7526. Baseline A: 0.02971 / 0.8143.

**Order.** Run 00 and 01 (seed 0) first. 02–04 do not need 00 to finish before they train, only before they are
compared, so they can run in parallel once the smoke test passes. Read 01 before committing GPU time to 04:
- If 01 recovers most of the gain, 02 is the likely winner.
- If it recovers none, 03 and 04 decide between FiLM and separate decoders.

One combined report compares A, 01, 02, 03 and 04. Its D5 figure (montage amplitude) shows whether each variant
removed the conflict.
