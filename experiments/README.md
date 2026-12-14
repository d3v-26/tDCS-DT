# Experiments

Each spec follows `.claude/skills/experiment-protocol`: one changed factor, defaults unchanged, 3 seeds, paired
subject-level CIs vs baseline A. Specs need user approval before code is written and before any sbatch.

| # | Spec | Question | GPU-h | Depends on | Status |
|---|---|---|---|---|---|
| 00 | `00-baseline-seeds.md` | Seed noise of baselines A/B | ~23 | – | proposed |
| 01 | `01-posthoc-montage-scale.md` | Is the montage conflict mostly amplitude? (no training) | ~0.3 per model | seed 0 now; seeds 1–2 after 00 | implemented |
| 02 | `02-montage-output-scale.md` | Learned per-montage gain (2 params) | ~17 | 00 for comparison | implemented |
| 03 | `03-film-decoder.md` | Montage FiLM in every decoder level (+2.3k params) | ~17 | 00 for comparison | implemented |
| 04 | `04-per-montage-decoder.md` | Separate decoder per montage (+4.9M params) | ~18 | 00 for comparison | implemented |

**Target to reproduce or beat** (external single run, per-montage decoders, code not used; test n=87):
All MAE 0.02885 / SSIM 0.8313; Old 0.01783 / 0.9048; Young 0.04066 / 0.7526. Baseline A: 0.02971 / 0.8143.

**Order.** Run 00 and 01 (seed 0) first. 02–04 do not need 00 to finish before they train, only before they are
compared, so they can run in parallel once the smoke test passes. Read 01 before committing GPU time to 04:
- If 01 recovers most of the gain, 02 is the likely winner.
- If it recovers none, 03 and 04 decide between FiLM and separate decoders.

One combined report compares A, 01, 02, 03 and 04. Its D5 figure (montage amplitude) shows whether each variant
removed the conflict.

## Run plan for 00–04 (every sbatch needs user approval)
**GPU setup per comparison.** The seed-0 baselines A/B ran on 1× RTX PRO 6000, fp32, batch 2. To pair with them,
keep 00, 02, 03 and 04 on the **same setup** (`slurm/train128.sbatch`). If the RTX queue is full, move the *whole*
comparison to 2× L4 (`slurm/train_l4.sbatch`, batch 1 per GPU, global batch 2). That includes re-training A seeds 0–2
there, and only after an L4 fp32 smoke test fits in 24 GB.

```bash
# 0. on a compute node: unit tests against HPG's MONAI 1.6.1 (exp 03/04 copy SwinUNETR.forward; the
#    test_encode_decode_equals_monai_forward test must pass there, it was verified locally on MONAI 1.5.2 only)
srun --partition=hpg-turin --gpus=l4:1 --cpus-per-task=4 --mem=32gb --time=00:30:00 envs/tdcs/bin/python -m pytest tests -q

# smoke tests (L4, ~15 min each): one per variant, plus the 2xL4 fp32 memory check
for c in montage_scale film per_montage_decoder; do
  sbatch --job-name=tdcs_smoke_$c --partition=hpg-turin --gpus=l4:1 --time=00:30:00 slurm/train128.sbatch \
    -config configs/p128_$c.yaml -amp bf16 -batch_size 1 -num_epochs 2 -limit_batches 20 -val_every 1 \
    -save_path Models/smoke_$c.pth
done
sbatch --job-name=tdcs_smoke_l4x2 --time=00:30:00 slurm/train_l4.sbatch -config configs/p128_ece_legacy.yaml \
  -num_epochs 1 -limit_batches 20 -val_every 1 -save_path Models/smoke_l4x2.pth

# 01 on the existing seed-0 models (no training), see 01 for the 3-step chain

# 02-04: 3 seeds each on 1x RTX (9 jobs, ~50 GPU-h)
for c in montage_scale film per_montage_decoder; do for s in 0 1 2; do
  sbatch --job-name=tdcs_${c}_s$s slurm/train128.sbatch -config configs/p128_$c.yaml -seed $s \
    -save_path Models/p128_${c}_s$s.pth
done; done
# then test.sbatch for each model, and one analyze.sbatch with --run A=... --run S=... --run F=... --run D=...
```
