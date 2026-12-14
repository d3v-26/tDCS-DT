---
name: tdcs-metrics
description: Canonical definitions of the tDCS-DT evaluation metrics and losses (MAE, MSE, SSIM, MSCR, the three ECE variants, montage accuracy, NegFrac) plus rules for computing them. Use when writing or changing losses, validation, test.py, analysis scripts, or when comparing numbers between runs or against the paper.
---

# tDCS-DT metrics

All reference implementations are in `utils.py` and `test.py`. Results are only comparable if every rule below holds. A change to any definition is a **user decision**: propose it, never change it silently.

## Evaluation conditions
- **Test set n=87** (Old 45, Young 42). The empty label `117166_C3Fp2` is excluded. Report All, Old and Young.
- Full volume. `SlidingWindowInferer(roi=(x,y,z), overlap=0.25, mode='gaussian')`, using `model.predict` (the classifier is not part of the map).
- Labels clipped at 3.0.
- **Metrics in fp32 outside autocast.** Only the network forward may run in bf16/fp16. SSIM computed in bf16 was a real bug (A2, NOTES 7d/10e).
- The model forward for the paper-comparison runs uses `-amp none` (fp32), as in `slurm/test.sbatch`.
- Per-sample metrics are averaged over samples, separately per group.

## Definitions (per volume, then the mean over samples)
| Name | Definition | Notes |
|---|---|---|
| MAE | `mean |out − label|` over the whole volume | Model selection uses val MAE |
| MSE | `mean (out − label)²` | |
| SSIM | `monai SSIMMetric(spatial_dims=3)` | fp32 |
| MSCR | `utils.mscr_loss`: MSE over voxels with `label > 1e-6` | Ignores background |
| ECE_eq2 | `utils.reg_ece_eq2`: Σ_i \|B_i\|/N · \|mean(pred_i) − mean(target_i)\|, M=10 equal-width bins over [min,max] pred | Paper Eq. 2 as printed; ≤ MAE; differentiable |
| ECE_legacy | `utils.reg_ece_legacy`: exact port of the original numpy code; mean of the per-bin MAE over the first 9 bins | **No gradient**: as a loss it only shifts the loss value. Current train default (`-ece legacy`) |
| ECE_unweighted | `utils.reg_ece_unweighted` | Comparison with NOTES 7b only |
| Accuracy | EfficientNet montage prediction on a centre crop vs the true montage | Was 50% (chance) with BatchNorm at batch 1; use `-montage_norm instance` |
| NegFrac | fraction of voxels < 0 | Should be ~0 with the `conv3relu` head |

- **The paper's ECE numbers are not reproducible** (NOTES 8c: the paper reports ECE > MAE, which is impossible for Eq. 2). Never claim an ECE improvement over the paper. Compare ECE only between our own runs, using the same variant.
- Training loss: `L1 + w_class·CE + w_ece·ECE` (paper: 1.0 / 0.5 / 0.5).

## Baseline to beat (NOTES 10l, test n=87, single seed)
| Group | Model | MAE | MSE | SSIM | ECE_eq2 |
|---|---|---|---|---|---|
| All | A legacy (`Models/p128_ece_legacy.pth`) | 0.02971 | 0.02523 | 0.8143 | 0.01641 |
| All | B eq2 | 0.03143 | 0.02288 | 0.8010 | 0.00863 |
| Old | A legacy | 0.01825 | 0.01677 | 0.8923 | 0.00931 |
| Young | A legacy | 0.04197 | 0.03430 | 0.7307 | 0.02401 |
| All | Paper Table 1 | 0.03836 | 0.02754 | 0.7275 | (0.04823, not comparable) |

## Adding a metric (proposed extensions)
These are more useful for tDCS than whole-volume voxel errors:
- Brain-masked MAE/MSE (mask = label > 1e-6, or a brain mask from T1).
- Error at the target region (e.g. DLPFC under F3), **99th-percentile |E|** (robust peak), and focality (volume above 50% or 75% of p99). Report the predicted value, the true value and the relative error.
- Uncertainty calibration if the model outputs variance: coverage of prediction intervals, NLL.

Rules for a new metric:
1. Add it as a pure function in `utils.py` with a docstring giving the formula.
2. Add a numerical unit test (`tests/`) with a hand-computed case. Include an empty-mask edge case.
3. Report it next to the existing metrics. Do not replace any of them.
4. Re-evaluate the baselines (A, B) with the new metric before using it to compare.

## Self-checks before trusting a number
- MAE ≥ ECE_eq2 on every volume.
- MSE ≥ MAE² (Jensen) on the per-volume means.
- n per group is 45/42 (or a documented subset).
- The model config (`x,y,z`, `head`, `montage_norm`, `feature_size`) comes from `<model>_last.pth['args']`. `test.py` already does this. Check its `Config:` line.
