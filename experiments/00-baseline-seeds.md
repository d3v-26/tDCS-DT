# 00-baseline-seeds
- Hypothesis: the A vs B differences in NOTES 10l (A better MAE/SSIM, B better MSE/ECE_eq2) hold across seeds. The seed-to-seed spread sets the smallest effect later experiments can claim.
- Change vs baseline: none. Same configs (`configs/p128_ece_legacy.yaml`, `configs/p128_ece_eq2.yaml`), seeds 1 and 2. Seed 0 = the existing models.
- Baseline: A legacy (`Models/p128_ece_legacy.pth`, seed 0)
- Primary metric: All-group MAE, B − A paired. Secondary: SSIM, MSE, ECE_eq2; Old/Young split; seed SD of each group mean.
- Success criterion: n/a (calibration run). Report mean ± SD over 3 seeds and the paired 95% subject-bootstrap CI for B − A.
- Risks / how it could fool us: `cudnn.benchmark` is non-deterministic, so even the same seed varies a little. That is fine because it is part of the noise we want to measure. Test logs of seed 0 lack the new diagnostics, so seed 0 is re-tested with the new test.py.
- Compute: 4 training runs × ~5.5 h × 1 RTX PRO 6000 ≈ 22 GPU-h, plus 6 test jobs × ~5 min ≈ 0.5 GPU-h (`hpg-rtx6000`), plus one CPU analysis job.
- Code changes: none to the model. This experiment uses the chore/foundations additions (config files, history CSV, per-sample/binned CSVs, report scripts).
- Status: proposed

## Job plan (on HiPerGator, after code sync and env extras; every sbatch needs user approval)
```bash
# 0. analysis extras in the env (once, on a compute node or via srun)
srun -p hpg-default --cpus-per-task=2 --mem=4gb --time=00:15:00 \
  envs/tdcs/bin/python -m pip install matplotlib scipy pyyaml pytest   # or: uv pip install --python envs/tdcs/bin/python ...

# 1. smoke test of the new outputs (L4, ~10 min)
sbatch --job-name=tdcs_smoke_chore -p hpg-turin --gpus=l4:1 --time=00:30:00 slurm/train128.sbatch \
  -config configs/p128_ece_legacy.yaml -amp bf16 -batch_size 1 -num_epochs 2 -limit_batches 20 -val_every 1 \
  -save_path Models/smoke_chore.pth      # bf16 bs1: fp32 bs2 needs 38.5 GiB (NOTES 10b), the L4 has 22 GB
#    check: Models/smoke_chore_history.csv has 2 rows; then
sbatch -p hpg-turin --gpus=l4:1 slurm/test.sbatch -save_path Models/smoke_chore.pth -results_path smoke_chore -limit 4 -amp bf16
#    check: Results/smoke_chore/{per_sample.csv,binned.csv,summary.json}

# 2. training: seeds 1, 2 for A and B (4 jobs, 1 GPU each)
for s in 1 2; do
  sbatch --job-name=tdcs_A_s$s slurm/train128.sbatch -config configs/p128_ece_legacy.yaml -seed $s -save_path Models/p128_ece_legacy_s$s.pth
  sbatch --job-name=tdcs_B_s$s slurm/train128.sbatch -config configs/p128_ece_eq2.yaml    -seed $s -save_path Models/p128_ece_eq2_s$s.pth
done

# 3. tests: all 6 models (seed 0 re-tested for the new CSVs; NIfTIs kept for the slice panels)
sbatch slurm/test.sbatch -save_path Models/p128_ece_legacy.pth    -results_path p128_ece_legacy
sbatch slurm/test.sbatch -save_path Models/p128_ece_eq2.pth       -results_path p128_ece_eq2
for s in 1 2; do
  sbatch slurm/test.sbatch -save_path Models/p128_ece_legacy_s$s.pth -results_path p128_ece_legacy_s$s
  sbatch slurm/test.sbatch -save_path Models/p128_ece_eq2_s$s.pth    -results_path p128_ece_eq2_s$s
done

# 4. report (CPU)
sbatch slurm/analyze.sbatch experiments/00-baseline-seeds/report Results/p128_ece_legacy \
  --paper --baseline A \
  --run A=Results/p128_ece_legacy,Results/p128_ece_legacy_s1,Results/p128_ece_legacy_s2 \
  --run B=Results/p128_ece_eq2,Results/p128_ece_eq2_s1,Results/p128_ece_eq2_s2 \
  --history A=logs/tdcs_p128_legacy_53532388.out --history B=logs/tdcs_p128_eq2_53532389.out
```

## Report contents (`experiments/00-baseline-seeds/report/`)
| Figure | Shows | Use |
|---|---|---|
| R1_group_bars | MAE/MSE/SSIM per cohort, A vs B vs paper, seed SD | headline result |
| R2_paired_scatter | per-sample MAE B vs A (below diagonal = B better) | is the gain broad or driven by a few samples? |
| R3_paired_diff_ci | paired Δ with 95% subject-bootstrap CI | is the difference real? |
| R4_slice_panels | T1 / ROAST / prediction / error, best/median/worst per cohort | qualitative result, failure modes |
| D1_subject_spread | per-sample MAE by cohort × montage, worst 5 labelled | outliers → data-quality checks |
| D2_error_by_magnitude | MAE, bias and error share by true \|J\| bin | background vs hot-spot error → which loss to try |
| D3_peak_field_error | relative error of p99 \|J\| per cohort | clinically relevant dose error |
| D4_learning_curves | train L1 and val MAE per epoch | more epochs vs a model/loss change |

`summary.md` has the tables and a "Diagnostics: where to improve next" section with the numbers behind each figure.
