# 01-posthoc-montage-scale
- Hypothesis: much of the gain reported for per-montage decoders comes from a montage-specific amplitude error. The shared model over-predicts F3-F4 and under-predicts C3-Fp2 and settles between them; the colleague's ±3% perturbation plot shows this pattern. A single scale factor per montage, fitted on validation, then removes most of that error with no retraining.
- Change vs baseline: no training. For a trained model, fit `s_F3F4`, `s_C3Fp2` on the **Val** split by minimizing full-volume MAE of `s_m · prediction`. Apply them on Test.
- Baseline: A legacy, the same model without scaling. Seed 0 now; seeds 1–2 when `00-baseline-seeds` finishes. Run it on B as well.
- Primary metric: All-group test MAE, scaled − unscaled, paired per sample.
  Secondary:
  - SSIM, MSE, and ECE_eq2 (calibration should improve if the hypothesis holds);
  - the Old/Young split;
  - the fitted `s_m` values themselves.
- Success criterion: paired ΔMAE < 0 with the 95% subject-bootstrap CI excluding 0. We also compare against the external single run (All MAE 0.02885, SSIM 0.8313):
  - ΔMAE ≤ −0.0005 (more than half of the external −0.00086): amplitude explains most of the gain, so prioritise 02;
  - ΔMAE ≈ 0: amplitude is not the story, so go to 03/04.
- Expected `s_m`: `s_F3F4` < 1 and `s_C3Fp2` > 1. The opposite signs in the perturbation plot predict this. If the fitted values disagree, that already says the conflict is not a global scale.
- Risks / how it could fool us:
  - Fitting on Test would leak. Fit on **Val only**, and put the fitted values in `summary.json`.
  - Val has n=44 subjects, so the `s_m` estimates are noisy. Report a bootstrap CI over Val subjects for each `s_m`.
  - MAE is minimized by a median-type estimator, so the s that minimizes MAE can differ from the s that minimizes MSE. Optimize MAE (the selection metric) and also report MSE.
- Compute: per model, one Val test job and one Test job (~5–10 min each, 1 GPU, L4 or RTX) plus a CPU fit job. About 0.3 GPU-h per model.
- Job chain (per model):
  ```
  sbatch slurm/test.sbatch -split Val -save_path Models/p128_ece_legacy.pth -results_path p128_ece_legacy_val   # keeps NIfTIs
  python experiments/scripts/fit_montage_scale.py --results Results/p128_ece_legacy_val --cache cache  # CPU job
  sbatch slurm/test.sbatch -save_path Models/p128_ece_legacy.pth -results_path p128_ece_legacy_scaled \
      -montage_scale Results/p128_ece_legacy_val/montage_scale.json
  ```
- Code changes (flags off = identical outputs):
  - `test.py -split Test|Val` (default Test). Val is evaluated exactly like Test.
  - `test.py -montage_scale F3F4=<s>,C3Fp2=<s>` (default none): multiplies the prediction before metrics and before saving.
  - New `experiments/scripts/fit_montage_scale.py` (CPU), using the Val prediction NIfTIs from `test.py -split Val`:
    - the optimum is exact, with no grid: Σ|s·p − t| = Σ p·|s − t/p|, so s is the median of t/p weighted by p/N_volume (voxels with p = 0 do not depend on s), read from a histogram with 5e-4 bins;
    - writes `Results/<name>_val/montage_scale.json` with s, the Val MAE before and after, and a subject-bootstrap CI.
  - Tests: a synthetic case where the label is 0.9 × pred for F3F4 and 1.1 × pred for C3Fp2 recovers s within one grid step; with no scale flag, test.py output is unchanged.
- Report: R1–R3 compare A with A+scale. Add the per-montage scale-ratio diagnostic (D5, see below) before and after scaling.
- Status: implemented and tested on CPU (branch `chore/foundations`); awaiting run approval
