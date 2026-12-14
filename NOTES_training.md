# Training pipeline: what was changed and why

Log of the 2026-11-25 rework of the tDCS-DT training pipeline (start: commit `b689107`).
Goal: find out why training was so slow and bring it in line with standard practice.

---

## 0. Setup

| What | Detail |
|---|---|
| Data | `tDCS_DT_data -> /blue/ruogu.fang/share/tDCS_DT/tDCS_DT` (symlink, git-ignored). Has `Train/Val/Test`, each with `T1/`, `J_F3F4/`, `J_C3Fp2/` and an id list (`train.npy`, ...). |
| Subjects | Train 354, Val 44, Test 44 (all files present). Two montages each, so 708 / 88 / 88 samples. |
| Volume shapes | 256³ (in-house, T1 `uint8`) and 260×311×260 (HCP, T1 `float32`). Labels are `float32`. |
| Python env | **`envs/tdcs`** (project-local `uv` venv, Python 3.12, git-ignored): torch 2.14.1+cu130, MONAI 1.6.1, nibabel 5.5.0, einops 0.8.2. Exact versions are in `requirements.lock.txt`, and setup commands are at the top of `requirements.txt`. The early benchmarks (3a/3b) used the `IXI_project/envs/crown` env, which has the same torch/MONAI versions. |
| Cluster rules | No compute on login nodes. Check `slurmInfo -u ruogu.fang` before submitting. L4 GPUs (`hpg-turin`) are OK to use; B200s were 100% busy. |

---

## 1. Why the original training was slow (diagnosis)

Measured on the real data:

1. **Everything was loaded eagerly as float64 when the dataset was built.**
   `CustomDataset.load_subjects` called `nib.load(...).get_fdata()` for every T1 and both J maps
   before training started. `get_fdata()` returns float64, about 168 MB per volume.
   - Measured: **76 s for 3 subjects** (cold GPFS read plus float64 conversion), so roughly
     **2.5 h before the first iteration** for the 354 training subjects.
   - RAM: 354 × 3 × 168 MB ≈ **180 GB** for the training split alone.
2. **CPU augmentation in the main process (`num_workers=0`) on float64 256³ arrays.**
   ScaleIntensity, crop, flips and rot90 ran in the training process.
   - Measured: **8.7 s per sample** for transforms alone, so ~1.7 h/epoch (708 samples) with the GPU idle.
3. **Full 256³ input to SwinUNETR, fp32, no AMP.** The stage-1 window attention
   (~6k windows × 343² × 3 heads) needs a single ~9.7 GB allocation. On an L4 (22 GB)
   **every 256³ config OOMs**, even bf16 + gradient checkpointing at batch 1 (benchmark job 52775040).
   On 80 GB GPUs it fits but is very slow. The montage EfficientNet-3D also runs on the full 256³ output.
4. **`torch.cuda.empty_cache()` every iteration** (and `del` of every tensor in `train_old.py`). This forces
   the caching allocator to give memory back and re-request it from the driver every step, which costs throughput.
5. **Per-iteration `print(..., flush=True)` of loss tensors**: forces a GPU→CPU sync every step.
6. **`reg_ece` in numpy.** `np.abs()` / `np.where()` on a CUDA tensor that requires grad raises an error, so the
   script cannot actually run on GPU as written. Even on CPU the result is a constant with **no gradient**,
   so the "ECE regulariser" never affected training. It also copied the full volume to host every step.

### Correctness bugs found along the way (train.py / test.py / utils.py)
- `train()` assigns `best_mae` inside the function: `UnboundLocalError` at the end of epoch 1.
- `validation()` never returns `avg_mae` (returns `None`), and `num_epochs` / `save_path` are undefined in `train()`.
- Subject list paths pointed to `Train_ACT/train.npy` and `Val_ACT/val.npy`, which don't exist.
- Validation used `RandSpatialCropd`, so the validation metric (and model selection) was random.
- `test.py` uses undefined names (`RandSpatialCrop`, `SSIMMetric`, `mscr_loss`, `create_test_dataloader` not imported,
  `x,y,z`), indexes `model(...)[2]` although the model returns 2 outputs, and saves NIfTIs with `np.eye(4)`.
- `requirements.txt`: torch 1.9 / torchvision 0.10, but the code imports `torchvision.models.swin_transformer`
  (needs torchvision ≥ 0.13). MONAI ≥ 1.5 removed `SwinUNETR(img_size=...)`.
- **Data issue: 18 subjects have a padded `J_C3Fp2` map** (280×331×280 vs T1 260×311×260):
  12 Train, 1 Val, 5 Test. The affine origin shifts by exactly 10 voxels × 0.7 mm, which is ROAST's padding.
  In the original pipeline the crop window was computed from the T1 and applied to the larger label, so those
  labels were **silently misaligned by 10 voxels**; at test time the shapes don't match.
  Verified: a 10-voxel symmetric centre crop gives brain-mask IoU **0.998** against that subject's `J_F3F4`
  (0.87 / 0.93 / 0.93 at offsets 0 / 5 / 15).
- **Augmentation semantics:** a left/right flip of a C3-Fp2 field produces a C4-Fp1 field while the label
  vector still says C3-Fp2. 90° rotations produce head orientations that never occur in the data.

---

## 2. What was changed

### `preprocess.py` (new): one-time NIfTI → `.npy` cache
- Reads each subject once (parallel `multiprocessing.Pool`) and writes `cache/<Split>/<id>_T1.npy`
  (min-max scaled to [0,1], identical to `ScaleIntensityd`, **float16**), `<id>_J_F3F4.npy` / `<id>_J_C3Fp2.npy`
  (float32 by default, `-label_dtype float16` optional), `<id>_affine.npy` (T1 affine, used to save predictions),
  and `ids.npy` (subjects that converted).
- Fixes the 18 padded labels with a symmetric centre crop. Skips (and logs) any other mismatch or corrupt file.
- Writes atomically (tmp + rename) and skips finished subjects, so a killed job can simply be re-run.
- **Why:** removes the hours-long startup and the 180 GB RAM need. Each sample becomes 2 small files that are
  memory-mapped, so a worker reads only the voxels of its crop.

### `utils.py`
- `TDCSDataset` replaces `CustomDataset` (no torchio needed). It is lazy and mmap-based: one sample per
  (subject, montage), same vector convention (`[[1],[0]]` = F3F4, `[[0],[1]]` = C3Fp2). Training uses a random crop;
  val/test use the full volume (deterministic).
- DataLoader: `num_workers` (default 8), `pin_memory`, `persistent_workers`, `prefetch_factor=4`, `drop_last` for train.
  T1 is sent as float16 and cast on GPU (half the host→device bytes).
- Spatial augmentation is **off by default** (`-spatial_aug` restores the original flips/rot90; see the L/R note above).
- `MultiModel`: works across MONAI versions (passes `img_size` only if supported). New options:
  `feature_size`, `use_checkpoint`, `use_flash_attention` (MONAI ≥ 1.5 fused attention; avoids the 9.7 GB attention matrix).
  New `predict()` = backbone + head only, used for sliding-window inference so the EfficientNet classifier no longer
  runs on every window. The montage vector is broadcast with `expand` (no copy) and over the batch, so
  `sw_batch_size > 1` works. State-dict keys are unchanged (`backbone.*`, `head.*`, `montage.*`).
- `reg_ece`: torch implementation (bucketize + scatter_add), runs on GPU and is **differentiable** through the per-bin
  errors (bin membership treated as constant). Empty bins are ignored. The original counted them as 0 and dropped the
  last bin through `np.diff(...)[:-1]`.
- `vector_class`: simplified to `argmax`.

### `train.py` (rewritten; original flag names kept)
- bf16 autocast (default; `-amp fp16` uses GradScaler, `-amp none` is fp32), TF32, `cudnn.benchmark`.
- No `empty_cache()`. Losses are accumulated on the GPU and synced only every `-log_every` steps. The log line shows
  s/it and time waiting on data, so input bottlenecks are visible.
- AdamW (lr 1e-4, wd 1e-5) with linear warmup + per-step cosine decay, gradient clipping 1.0. The original was Adam
  with a constant lr of 1e-3, which is high for a Swin transformer.
- Same loss: `L1 + 0.5·CE + 0.5·ECE` (weights are now flags `-w_class`, `-w_ece`).
- Validation every `-val_every` epochs (default 2), full-volume sliding window (gaussian blending, overlap 0.25).
  Saves the best `state_dict` to `-save_path` and a full resumable checkpoint to `*_last.pth` every epoch (`-resume`).
- Optional `-use_checkpoint`, `-flash_attention`, `-compile`. `-limit_batches` is for smoke tests.
- `-root_dir` now points to the **cache** directory (default `cache`).

### `test.py` (rewritten)
- Uses the cache. Full-volume sliding window. Metrics: MAE, MSE, SSIM, ECE, MSCR (see section 6),
  montage accuracy (classifier on the centre `roi` crop). Labels are clipped at 3.0 as in the original.
  Results are reported for All / Old (256³) / Young (HCP) as before. Predictions are saved with the real T1 affine.

### SLURM / misc
- `slurm/preprocess.sbatch` (hpg-default, 16 CPU, 96 GB) and `slurm/train.sbatch` (hpg-turin, `gpus=l4:1`, 12 CPU).
- `.gitignore`: data link, `cache/`, `Models/`, `Results/`, `logs/`, `*.pth`.
- `logs/bench_gpu.py` + `logs/bench.sbatch`: per-config GPU step-time and memory benchmark.

---

## 3. Benchmarks

### 3a. Data pipeline (real data)
| | Original | New |
|---|---|---|
| Dataset construction | ~25 s/subject (eager `get_fdata`, float64), so ~2.5 h + ~180 GB RAM for Train | instant (lazy mmap; one-time `preprocess.py` job instead) |
| Per-sample CPU work | 8.7 s (float64 MONAI transforms, main process) | crop from mmap in 8 workers. Measured **data wait ≈ 0.01 s/it** in training (smoke job 52778638, L4) |

### 3b. One training step (forward + backward + AdamW; random tensors, full MultiModel incl. EfficientNet, `logs/bench_gpu.py`)

**RTX PRO 6000 Blackwell, 96 GB** (jobs 52778637, 52779442):

| Config | s/it | s/sample | peak GiB |
|---|---|---|---|
| 256³ fp32 bs2 (**original config**), with or without empty_cache | OOM | | |
| 256³ fp32 bs1 | OOM | | |
| 256³ bf16 bs2 (± flash, ± checkpointing) | OOM | | |
| **256³ bf16 bs1** | **1.18** | 1.18 | 74.0 |
| 256³ bf16 bs1 + grad checkpointing | 1.35 | 1.35 | 41.2 |
| 192³ bf16 bs1 | 0.48 | 0.48 | 30.2 |
| 192³ bf16 bs2 | 0.82 | 0.41 | 60.1 |
| 128³ fp32 bs2 | 0.32 | 0.16 | 38.5 |
| **128³ bf16 bs2** | **0.27** | 0.13 | 20.5 |
| 128³ bf16 bs2 + grad checkpointing | 0.31 | 0.16 | 11.8 |
| 128³ bf16 bs8 | 0.94 | 0.12 | 81.4 |

**NVIDIA L4, 22 GB** (jobs 52775040, 52775623, 52776545): every 256³, 192³ and 160³ config OOMs, and 128³ fits only at bs1
(backbone alone: 8.2 GiB at bs1, 16.4 GiB at bs2). The 256³ failure is the 9 GiB softmax of the stage-1 Swin window attention.
Real training at 128³ bs1 on an L4: **0.66 s/it** (smoke job 52778638).

**Takeaways**
- The original setup (256³, fp32, batch 2) **does not fit on any GPU available here**, not even 96 GB. bf16 autocast is
  what makes full-volume training possible at all.
- `use_flash_attention` in MONAI 1.6.1 SwinUNETR made **no measurable difference** (identical 74.0 GiB and 1.18 s/it).
  The flag stays in the code but is not recommended.
- Estimated epoch time (708 samples, without validation):
  - 256³ bf16 bs1 on one RTX PRO 6000: ~14 min/epoch, so ~28 h for 120 epochs. **About 7 h on 4 GPUs with DDP.**
  - 128³ bf16 bs2 on one RTX PRO 6000: ~1.6 min/epoch. On an L4 at bs1: ~7.8 min/epoch.

### 3c. Multi-GPU
`train.py` supports DDP via `torchrun`. `-batch_size` is per GPU. The training set is sharded with `DistributedSampler`,
validation is split across ranks and all-reduced, and only rank 0 logs and saves.
Example: `python -m torch.distributed.run --standalone --nproc_per_node=4 train.py ...`

**Verified (job 52780102, 2× L4, 128³ bs1/GPU):** 2-epoch DDP run, then `-resume` from `*_last.pth` to epoch 3,
then `test.py` on the saved weights. All three ran without errors. Val MAE went down each epoch and best-checkpoint saving
worked. Steady state was ~0.7 s/it per rank, with data wait ≤ 0.05 s/it.

### 3d. Full cache build
`preprocess.py` on all splits (job 52779487, hpg-milan): **22 s wall** for 442 subjects, 0 skipped or failed.
Train 354 / Val 44 / Test 44 cached. `logs/verify_cache.py` (job 52780582) re-read 4 subjects from NIfTI:
T1 max error 2.4e-4 (float16 rounding), both J maps bit-identical (including a padded C3Fp2 that was centre-cropped),
label file counts 708 / 88 / 88, no `.tmp` leftovers.

---

## 4. Open decisions / next steps
- ~~Crop size~~: **decided 256³ (full volume) on RTX PRO 6000**, see section 5.
- **Crop size on L4.** 256³ does not fit on 22 GB without flash attention. Smaller crops (128³ to 192³) are the
  standard SwinUNETR setting, but the E-field depends on whole-head geometry, so patches lose global context.
  Needs an accuracy comparison, not just speed.

---

## 5. Production run setup (2026-11-25)

**Env.** Created `envs/tdcs` with `uv` on a compute node. `einops` had to be added by hand: MONAI's SwinUNETR imports it
through `optional_import`, so `pip install monai` does not install it, and the first smoke job (52782403) failed with
`No module named 'einops'`. It is now pinned in `requirements.txt`. Training does not need torchio or torchvision.
Only `train_old.py` imports them.

**GPUs: how many RTX PRO 6000s?** One is enough for 256³ (bf16, bs1: 74 GiB of 96). Batch size 2 per GPU OOMs even on
96 GB, so global batch = number of GPUs. **2 GPUs were chosen:** global batch 2 matches the paper (the original code defaulted to `-batch_size 1`), and it is
about 1.7× faster than one GPU. 4 GPUs would double the global batch to 4 and need an lr re-check, for diminishing returns.

**`slurm/train.sbatch`** now targets `hpg-rtx6000`, `--gpus=rtx_pro_6000:2`, 16 CPU, 128 GB, 3 days. It launches through
`torch.distributed.run` with nproc = number of allocated GPUs (`--gpus=rtx_pro_6000:1` also works), and runs
256³, bs1/GPU, 120 epochs, with `envs/tdcs` as the default Python. `slurm/preprocess.sbatch` also uses `envs/tdcs` now.

**Smoke test at 256³ on real data** (job 52782463, 2× RTX PRO 6000, 30 steps + val limited to 30 samples/rank):
1.50 s/it at iteration 30 and still falling after warmup (single-GPU benchmark: 1.18 s/it). Data wait 0.03 s/it.
Validation took 66 s for 30 samples per rank, so about 1.6 min for the full 88 samples.
Estimate: 354 steps × ~1.4 s ≈ 8.5 min/epoch, plus validation every 2 epochs, gives **~18 h for 120 epochs**.

**Full run submitted: job 52782720** → `Models/best_model.pth` (best val MAE) and `Models/best_model_last.pth`
(resumable every epoch). Log: `logs/tdcs_train_52782720.out`.

---

## 6. MSCR metric restored (2026-11-25)

The original `test.py` reported "MSCR" via `mscr_loss`, which is not defined in any commit of the repo. The original
`train.py` had already replaced it with `reg_ece` as the training loss (`loss3 = reg_ece(...) #mscr_loss(...)`), so the
training loss is unchanged.

The user found a definition in an earlier session. It is now `utils.mscr_loss` and is reported by `test.py` next to ECE:
**masked MSE over voxels with label > 1e-6**, i.e. `sum((pred - label)^2 on mask) / mask count`.
- Despite the name, it is not a calibration measure. It is an error measure restricted to voxels that carry current.
- Background false positives (pred > 0 where label = 0) are not penalised. The full-volume MAE/MSE cover those.
- Provenance is unconfirmed (not in the repo history). Check it against the paper's methods section before comparing numbers.
- The implementation (`(pred-label)[mask]`) was checked numerically against the pasted original (5 random volumes: identical values; empty mask returns 0).

---

## 7. Training outcome, test results, comparison with the paper, code audit (2026-11-26)

### 7a. Training run (job 52782720)
COMPLETED in 15 h 12 min on 2× RTX PRO 6000 (2026-11-25 12:51 to 2026-11-26 04:03), exit 0, no NaN/errors. 1.19 s/it, data wait ≈ 0.
- Val MAE (every 2 epochs): 0.341 (ep 2) → 0.042 (ep 20) → **best 0.03869 at epoch 48** → drifts up to 0.0410 at epoch 120 (mild overfitting; the last ~70 epochs did not help).
- `Models/best_model.pth` = epoch 48. `Models/best_model_last.pth` = epoch 120 (resumable).
- Late-training loss scale: L1 ≈ 0.04, ECE ≈ 1.1–2.0 (dominates the total), CE ≈ 0 on most steps but spikes to ~1 (window average) in about half of the logged windows, even at the end.

### 7b. Test (job 52911567, `slurm/test.sbatch`, 1× RTX PRO 6000, 5 min)
`test.py` on `Models/best_model.pth`, 256³ sliding window, labels clipped at 3.0. Log: `logs/tdcs_test_52911567.out`. Predictions: `Results/best_model/*_output_J.nii.gz` (88 files).

| Group | MAE | MSE | SSIM | ECE (`reg_ece`) | MSCR | Montage acc. |
|---|---|---|---|---|---|---|
| All (n=88) | 0.03420 | 0.02594 | 0.74383 | 0.49968 | 0.06450 | 50.0 % |
| Old (n=46) | 0.02329 | 0.01757 | 0.80405 | 0.65397 | 0.06861 | 50.0 % |
| Young / HCP (n=42) | 0.04616 | 0.03509 | 0.67787 | 0.33070 | 0.06000 | 50.0 % |

### 7c. Comparison with the published numbers
Paper: Stolte et al., MICCAI 2024, LNCS 15002, pp. 465–475, https://papers.miccai.org/miccai-2024/paper/1533_paper.pdf

| | MAE | MSE | SSIM | ECE |
|---|---|---|---|---|
| Paper full model (Table 1) | 0.03836 | 0.02754 | 0.7275 | 0.04823 |
| **Ours, All** | **0.03420** | **0.02594** | **0.7438** | not comparable |
| Paper older adults (Table 2) | 0.02408 | 0.01885 | 0.8208 | 0.02821 |
| **Ours, Old** | **0.02329** | **0.01757** | 0.8041 | |
| Paper HCP (Table 2) | 0.05401 | 0.03706 | 0.6254 | 0.07017 |
| **Ours, Young** | **0.04616** | **0.03509** | **0.6779** | |

Paper Table 1 ablation (for reference): L_MAE 0.03702 / 0.02727 / 0.6658 / 0.05172; L_MAE+L_CE 0.04272 / 0.03779 / 0.7215 / 1.062;
L_MAE+L_ECE 0.04790 / 0.03049 / 0.6078 / 0.04980.

- Regression metrics match or beat the paper everywhere except Old SSIM (0.804 vs 0.821). The older-vs-younger gap is reproduced.
- The SSIM values were computed under bf16 autocast (see 7e, A2), so they may shift slightly once recomputed in fp32.
- **ECE cannot be compared.** `logs/ece_variants.py` (output `logs/ece_variants.out`) recomputes three definitions on the saved predictions:

| ECE definition | All | Old | Young |
|---|---|---|---|
| HEAD `reg_ece` (unweighted mean over non-empty bins) | 0.49977 | 0.65404 | 0.33081 |
| Original numpy `reg_ece` (empty bins = 0, top bin dropped) | 0.48153 | 0.62279 | 0.32681 |
| Paper Eq. 2 as printed (Σ \|B_i\|/N · \|mean pred − mean target\|) | 0.01805 | 0.01153 | 0.02520 |

  Eq. 2 is count-weighted, so it can never exceed MAE: either reading of a_i gives exactly MAE or ≤ MAE. The paper reports ECE > MAE
  (0.04823 vs 0.03836, and 1.062 vs 0.043), so its ECE was not computed with Eq. 2 as printed. The code that produced it is not in the repo,
  and the original `test.py` never reported ECE.

Paper setup vs our run (from the paper text):
- Paper: 128³ crops, flips plus intensity shift at p=0.1, 128³ sliding-window eval, batch 2, AdamW, loss weights 1 / 0.5 / 0.5, 1× A100, ~5 days.
- Ours: 256³ full volume, no augmentation, global batch 2 (1 per GPU), AdamW plus cosine schedule, same loss weights, 15 h.
- Paper split 708 / 88 / 88 volumes, 52 % older and 48 % younger, matches ours. The paper does not report montage accuracy or MSCR.

### 7d. Code audit: original (`b689107`) vs HEAD vs paper
This was a read-only audit by a subagent. A1 (BatchNorm default) and A2 (autocast) were spot-checked by hand.

**Bugs**
- **A1. Montage accuracy is exactly 50 % in every group.** For each test subject exactly one of the two montages is "correct", so the
  classifier predicts from the head and ignores the montage.
  - Cause (likely, not yet confirmed by a run): MONAI EfficientNet uses BatchNorm by default
    (`norm=("batch", {"eps":1e-3,"momentum":0.01})`, `utils.py:151` uses the default). Training ran at batch 1 per GPU without SyncBN, so
    train mode normalizes each sample on its own statistics, while eval uses running stats that mix both montages.
  - The original code has the same issue (its default batch was 1). It does not affect the regression output, because SwinUNETR uses instance norm.
  - The CE spikes in training fit this explanation (confidently wrong steps).
  - Fix: confirm by evaluating with the BN layers of `model.montage` in train mode, or by recalibrating BN stats. Then retrain with
    `nn.SyncBatchNorm.convert_sync_batchnorm` or EfficientNet `norm="instance"`/`"group"`.
- **A2. SSIM is computed in bf16.** `test.py:69` wraps the whole loop in autocast, and MONAI `SSIMMetric` uses conv3d, which autocast casts to bf16.
  MAE, MSE, ECE and MSCR are unaffected. Fix: compute the metrics outside autocast.
- **A3. ECE definition.** Neither HEAD nor the original `reg_ece` is Eq. 2. HEAD includes the top bin and ignores empty bins, so it is ≥ the original.
  Report all variants with labels (see 7c).

**Departures that may matter**
- **B1. The ECE loss dominates training.**
  - It is an unweighted mean over 10 equal-width prediction bins, so a few hot-spot voxels (electrode/scalp, labels up to 14–32) control it.
  - The per-voxel gradient is about 10⁴–10⁵× larger than L1's on those voxels.
  - Training labels are **not** clipped at 3.0, while test labels are (same as the original). About 0.02–0.17 % of voxels are above 3.
  - The original numpy ECE was a constant with no gradient, so it never trained the model. HEAD's differentiable version is a real change
    in the objective, consistent with the paper's "backpropagate all losses".
  - Options: a count-weighted, calibration-style term; consistent clipping; or the L_MAE-only ablation, which is nearly as good in the paper.
- **B2. No augmentation.** Spatial augmentation is off by default (`-spatial_aug`), and the intensity shift is missing in both the original
  (imported, never used) and HEAD. At 256³ the Old volumes get no random crop either.
  - Add `RandShiftIntensity`. L/R flips are valid for F3-F4 (symmetric montage) but not for C3-Fp2 (it becomes C4-Fp1). AP/SI flips are never valid.
- **B3.** 256³ instead of the paper's 128³ (deliberate). The crop on HCP 260×311×260 is valid and nothing is padded.
- **B4.** The head is a single 1×1×1 conv (same as the original). Paper Fig. 1 shows 3×3×3 conv + BN + ReLU. Outputs can be negative.
- **B5.** The optimizer differs from the original (Adam at constant 1e-3). This is documented in section 2. The paper only says AdamW.
- **B6.** Global batch 2 = 1 per GPU. ECE is computed per volume rather than pooled over 2, and BN sees batch 1.
  Correction made to section 5: the original default was batch 1; batch 2 comes from the paper.
- **B7.** Sliding-window blending is `gaussian` instead of the original `constant` (small effect).
- **B8.** `SSIMMetric` uses default `data_range=1.0`, while labels are 0–3 and SSIM covers the full volume including background
  (same as the original). Only compare like with like.

**Minor**
- Logging:
  - Logging is triggered by the global `it_num % 20`, but the sums reset each epoch, so the last 14 steps of every epoch are never logged.
  - The train losses shown are rank 0 only.
- Resume: does not save RNG state, and assumes the same GPU count.
- `-spatial_aug` rot90 breaks collation for non-cubic crops.
- `-batch_size` default changed from 1 to 2 (the sbatch overrides it to 1).
- Val labels are unclipped and test labels are clipped, so val MAE 0.0387 and test MAE 0.0342 are not directly comparable.
- Validation round-robin split gives rank 0 all F3F4 and rank 1 all C3Fp2. This is harmless for the all-reduced mean, but biased with `-limit_batches`.
- Saved NIfTIs have the correct T1 affine but no copied header.
- `test.py:78` runs an extra 256³ backbone pass just for the classifier.

**Checked OK**
- Architecture: SwinUNETR args and MONAI defaults are identical, and so is the EfficientNet config.
- Montage injection is equivalent. The classifier gets the non-detached prediction, as in the paper. `predict()` matches `forward()`.
- State-dict keys are unchanged.
- CE logits/targets and montage convention are correct. L1 is identical to the original.
- Data: label/T1 pairing, per-volume min-max, float16 T1 precision, and the padded-label fix are correct.
- Old/Young grouping is 46/42. Label clip 3.0 is the same as the original.
- DDP: `set_epoch`, `drop_last`, grad clipping after all-reduce, all-reduced validation, and rank-0 save of the unwrapped model are correct.
- Resume restores model, optimizer, scheduler, scaler, epoch, best and iteration count.

### 7e. Next steps (priority order)
> **Status 2026-11-30:** 1–4 implemented (section 10). 1 is being re-run (job 53532390); 2–4 are in the 128³ runs A/B. 5: early stopping added (`-patience 15`); L_MAE-only ablation not run yet.

1. Fix A2 (metrics outside autocast) and re-run the test. Fast, no retraining needed.
2. Confirm A1 (BN), then retrain with SyncBN or instance/group norm in EfficientNet.
3. Choose one ECE definition (train loss and reported metric), and clip labels consistently in train, val and test.
4. Add intensity-shift augmentation, plus montage-valid flips (L/R for F3-F4 only).
5. Optionally try early stopping or fewer epochs (best was epoch 48 of 120), and an L_MAE-only ablation.

---

## 8. ECE research: original code vs HEAD vs paper (2026-11-30)

Sources: paper PDF text (Sec. 2.4, Eq. 1–2, Tables 1–2, Fig. 1), `git show b689107:utils.py`, HEAD `utils.py`.
Scripts and outputs: `logs/ece_research/` (`ece_candidates.py/.out`, `empty_labels.py/.out`). SLURM jobs 53520927, 53521677.

### 8a. What the paper says
- Eq. 1: `L = 1.0·MAE + 0.5·CE + 0.5·ECE`, all backpropagated.
- Eq. 2: `ECE = Σ_i |B_i|/N · |a_i − c_i|`, M bins. Text: "takes the residual differences between the predicted and target values,
  then it bins them according to the ranges of the predicted values"; "we bin the prediction values and measure the residual error as a
  measure of accuracy". M is not given. The weights are bin **counts** (|B_i|/N), not bin widths.
- Fig. 1 head block: **3×3×3 Conv → BatchNorm → ReLU**, so the paper's output is non-negative.

### 8b. What the code does
| | Bin weights | Per-bin quantity | Empty bins | Top bin | Gradient |
|---|---|---|---|---|---|
| Paper Eq. 2 | count \|B_i\|/N | \|a_i − c_i\| | contribute 0 | included | yes ("backprop all") |
| Original numpy `reg_ece` | bin width (all equal → plain mean) | mean \|pred − target\| | counted as 0 | dropped (`np.diff[:-1]`), max voxel excluded (`<`) | none; `np.abs` on a CUDA grad tensor raises, so this code cannot have produced the paper's training |
| HEAD torch `reg_ece` | plain mean over non-empty bins | mean \|pred − target\| | ignored | included | yes |

Neither code version implements Eq. 2. Both take an unweighted mean of per-bin MAE. The few top bins (electrode/scalp hot spots, a handful of voxels)
then count as much as the bin holding ~90 % of the volume. This is why HEAD ECE is ~0.49 (14× MAE) and why the ECE loss (1–2) dominated training (B1).

### 8c. Candidate definitions on the saved test predictions (`Models/best_model.pth`, labels clipped at 3, M=10, n=87)
| Definition | All | Old | Young | Old < Young like the paper? |
|---|---|---|---|---|
| Paper | 0.04823 | 0.02821 | 0.07017 | yes |
| HEAD (unweighted per-bin MAE) | 0.490 | 0.639 | 0.331 | **no** |
| Unweighted per-bin \|bias\| | 0.300 | 0.416 | 0.177 | no |
| **Eq. 2, a_i − c_i = mean pred − mean target (per-bin bias), full volume** | 0.0181 | 0.0114 | 0.0252 | **yes** (ratio 2.2 vs paper 2.5) |
| Eq. 2 with mean \|residual\| per bin | = MAE exactly (0.0344) | | | |
| Eq. 2 bias, label > 1e-6 voxels only | 0.0442 | 0.0432 | 0.0453 | no (flat) |
| Fixed bins on [0, 3] | ≈ same as the full-range versions | | | |

- No definition reproduces all of the paper's numbers. The count-weighted Eq. 2 can never exceed MAE on the same voxels, but the paper reports
  ECE > MAE (0.048 vs 0.038), and 1.062 for L_MAE+L_CE. Those values look like an unweighted variant computed differently from the released code.
  The paper's ECE numbers are therefore not reproducible from either the paper or the repo.
- **Recommended:** Eq. 2 as printed with the standard regression-calibration reading: bin voxels by predicted value (M=10, equal width over
  [min, max] pred), and use `Σ |B_i|/N · |mean(pred_i) − mean(target_i)|`. It matches the printed equation, gives the paper's Old < Young ordering,
  is on the same scale as MAE (so as a loss it no longer swamps L1), and measures calibration (per-bin bias) rather than repeating MAE.
  Keep the legacy value in the test log, labelled `ECE_legacy`, for comparison.

### 8d. Other issues found
- **Three labels are all zeros in the source data** (max 0, verified in the original NIfTIs; the other montage of each subject is fine):
  Train `101915_F3F4` and `103111_C3Fp2`, Test `117166_C3Fp2`. These are failed ROAST runs. The two train samples teach "predict zero" and the
  test sample distorts every test metric. Exclude them in `preprocess.py`/`TDCSDataset`, and report the test set as n=87.
  `/orange/ruogu.fang/trials/ACT/tDCS_DT/tDCS_DT` is a **byte-identical copy** (same file list, all files `cmp`-equal; copied 2025-12-08 from
  the 2025-12-01 `/blue` share; job 53523051, `logs/data_compare/`). It has the same 3 empty labels, so there is no complete version of these there.
  The extra files on disk (Train J_C3Fp2 359 / T1 360 vs 354 ids) are not in the id lists and are unused.
- **Negative predictions.** The 1×1×1 conv head has no activation: 34 % of voxels are predicted < 0 (min −0.24); for Old F3F4 it is ~70 %, mostly
  background. The paper's head ends in ReLU (Fig. 1). Fix: add the paper's head (3×3×3 conv + norm + ReLU), or at least clamp the output at 0.
  BatchNorm in the head at batch 1 has the same problem as A1, so use InstanceNorm there unless the batch is ≥ 2 per GPU with SyncBN.
- Unchanged from 7d: A1 (montage accuracy 50 %, EfficientNet BN at batch 1), A2 (SSIM in bf16), labels clipped at 3 only at test time.

---

## 9. Why training went wrong: log and gradient diagnostics (2026-11-30)

### 9a. Training-log trajectory (job 52782720, per-epoch means of the logged windows)
| Epoch | L1 | CE mean / max | ECE mean (min–max) | 0.5·ECE / L1 |
|---|---|---|---|---|
| 2 | 0.363 | 0.67 / 1.95 | 0.77 | 1.1 |
| 3–10 | 0.32 → 0.10 | **0.000** | 0.76 | 1.2–3.8 |
| 20 | 0.0445 | 0.61 / 2.2 | 0.77 | 8.6 |
| 48 (best) | 0.0414 | 0.42 / 2.2 | 0.79 | 9.5 |
| 80 | 0.0433 | 0.45 / 1.7 | **1.50** (0.98–2.26) | 17 |
| 120 | 0.0433 | 0.10 / 0.6 | 1.48 | 17 |
- **The ECE loss is never minimised:** flat at ~0.76 for 60 epochs, then it doubles.
- **Train L1 stalls at 0.043 from epoch 20 to 120** while lr is still ~1e-4. It is not overfitting (train L1 does not fall), yet val MAE gets worse after epoch 48.
- CE is exactly 0 in epochs 3–10, then gets worse (0.3–0.9 mean, spikes to 2.8).

### 9b. Per-term gradient norms (job 53523267, `logs/ece_research/grad_diag.py`, 8 real train samples, train mode, bf16, unclipped labels)
Typical values (grad-clip threshold in train.py = 1.0):

| | L1 | 0.5·CE | 0.5·ECE (HEAD) | 0.5·ECE (Eq. 2) | update scaled by clip |
|---|---|---|---|---|---|
| epoch 48 | 0.4–1.6 | ~0 on most samples, **146–474 on one** | 0.6–3.5 | 1.05–1.14 | ×0.28–1.0; **×0.002** on the CE spike |
| epoch 120 | 0.6–1.2 | ~0, up to 1.5 | **1.0–24** | 1.1–1.2 | **×0.04–0.8** |

- **HEAD ECE gradient is roughly orthogonal to L1** (cos −0.34…+0.33) and up to 25× larger. Clipping scales the summed gradient, so the update direction is mostly ECE and the effective L1 step shrinks to 4–20 %. This is why train L1 stalls.
- **The ECE loss drives the output toward the hot spots:** predicted max grows from 1.2–4.5 (epoch 48) to **6.4–15.0 (epoch 120)**. Unclipped labels reach 23–124 at the electrodes, and the top ECE bins hold 20–200 voxels, yet each bin counts 1/10 of the loss. Bin edges move with pred min/max, so the objective keeps shifting (ECE goes up as pmax grows). The MAE cost of those overshoots is why val MAE drifts up after epoch 48.
- **Eq. 2 (count-weighted bias) has a stable gradient (~1.1, about the size of L1's)**, so it would not dominate.
- **This is a behaviour change introduced by the rework.** The original numpy `reg_ece` had no gradient (and could not run on CUDA), so the original repo effectively trained L1 + CE. HEAD made the unweighted ECE differentiable, and that loss is what destabilised training.
- **CE / BatchNorm (confirms A1):** in train mode (BN on batch-1 statistics) the classifier is correct on 8/8 samples with CE ≈ 0. In eval mode, on the *same* output map, logits are erratic (e.g. [82, −28] for a C3Fp2 sample, [−0.55, 4.8] for an F3F4 sample), about 50 % correct. BN backprop at batch 1 also gives rare gradient spikes of 100–500 (the CE spikes in the log). Those steps are clipped to ×0.002, so they are effectively lost.

### 9c. Fixes indicated
> **Status 2026-11-30:** all four applied in code (uncommitted) and used in the 128³ runs; details in section 10c.

1. ECE: switch to Eq. 2 (count-weighted per-bin bias) for both loss and metric, or drop it as a loss (the paper's L_MAE-only ablation is nearly as good).
2. Clip training labels at 3.0 like test (or at least use the same value in train, val and test).
3. EfficientNet `norm="instance"` (or SyncBN with batch ≥ 2/GPU). Head per Fig. 1 with ReLU, using InstanceNorm.
4. Drop the 3 empty labels. Then early stopping or about 60 epochs.

---

## 10. Paper-comparison runs: 128³, fp32, two ECE variants (2026-11-30)

### 10a. What the paper ran (Sec. 2.2 / 2.5 of the MICCAI PDF)
- "crops images into 128 × 128 × 128 inputs … random data flips and intensity shifts both at a probability of 0.1. The validation
  and testing are evaluated over the entire image inputs using 128 × 128 × 128 windows using a sliding window function."
- 1 A100, ~5 days, batch size 2, AdamW. Fig. 1 head: "3x3x3Conv BatchNorm ReLU". ROAST failures were meant to be excluded.
- Not stated: label clipping, number of epochs, early stopping, flip axes, number of ECE bins M.
- So our 256³ full-volume setup (sections 5–7) is a departure from the paper. These runs go back to the paper's 128³ setup.
- Sources used for the decisions in 10c: paper PDF https://papers.miccai.org/miccai-2024/paper/1533_paper.pdf ;
  Group Normalization (Wu & He) https://arxiv.org/abs/1803.08494 ; No New-Net / nnU-Net https://arxiv.org/pdf/1809.10483 ;
  normalization at limited batch size https://arxiv.org/pdf/2011.11559 ; ReLU output / dying ReLU https://arxiv.org/abs/2005.06195 ;
  flips only preserve labels for symmetric targets https://arxiv.org/html/2407.08948v1 .

### 10b. Decisions (user, 2026-11-30)
- **ECE:** train two models that differ only in the ECE term:
  - **A, `-ece legacy`:** exact torch port of the original numpy `reg_ece` (commit `b689107`): plain mean of |pred−target| over
    the first 9 of 10 equal-width prediction bins, empty bins = 0, run under `no_grad`. Like the original, **it has no gradient**,
    so A effectively trains L1 + 0.5·CE (what the original repo did). The value is still logged and added to the total.
  - **B, `-ece eq2`:** paper Eq. 2, count-weighted per-bin bias `Σ |B_i|/N · |mean pred − mean target|`, differentiable,
    weight 0.5. Its gradient is about the size of L1's (9b), so it should not dominate the way the HEAD unweighted ECE did.
  - `-ece unweighted` (the HEAD loss that destabilised the 256³ run, section 9) is kept for reference only. `test.py` reports all three.
- **Precision: fp32**, as in the original code (no autocast). At 128³ bs2 it costs ~18 % more time than bf16 (3b: 0.32 vs 0.27 s/it,
  38.5 vs 20.5 GiB), so bf16 no longer pays for itself. `-amp none` now also turns matmul TF32 off (`train.py`), giving PyTorch defaults
  (matmul fp32, cuDNN conv TF32) like the original. With bf16/fp16 AMP, TF32 stays on.
- **Crop: 128³** random crops, batch 2, 1 GPU; validation/test with a 128³ sliding window over the full volume (paper setup).

### 10c. Shared settings in both runs (the fixes from 9c)
| Item | Original code | Now | Why |
|---|---|---|---|
| Output head (`-head conv3relu`) | 1×1×1 conv, no activation (34 % negative voxels) | 3×3×3 conv → ReLU | Paper Fig. 1. The norm layer is left out: with 1 output channel, Instance/BatchNorm rescale the whole E-field map per volume/batch and remove its absolute scale. `-head paper` (with BatchNorm) is available. |
| Montage classifier norm (`-montage_norm instance`) | BatchNorm (accuracy 50 % in eval at batch 1, A1/9b) | InstanceNorm (affine) | Group Norm (Wu & He), nnU-Net: BN fails at batch 1–2. |
| Label clip (`-label_clip 3`) | clip at 3 at test only | clip at 3 in train, val and test | Same target for training and scoring. |
| Empty labels | used | `EXCLUDE` in `utils.py`: Train 101915_F3F4, 103111_C3Fp2; Test 117166_C3Fp2 (test n=87; `-include_empty` to keep) | Failed ROAST runs (8d). |
| Augmentation (`-aug paper`) | flips on 3 axes + rot90 for both montages | L/R flip p=0.1 for F3-F4 only + intensity shift ±0.1 p=0.1 | Paper augmentation without flips that turn C3-Fp2 into C4-Fp1 (a montage not in the data). |
| Stopping (`-patience 15`) | 120 epochs, best val MAE kept | max 120 epochs, best val MAE kept, early stop after 15 validations (30 epochs) without improvement | 256³ run peaked at epoch 48. |

`test.py` reads head / montage_norm / roi / feature_size from the checkpoint, runs only the network forward under autocast
(`-amp`, default bf16) and **all metrics in fp32** (fixes A2), and reports ECE_eq2 / ECE_legacy / ECE_unweighted, MSCR, accuracy and NegFrac.

### 10d. Smoke test (job 53530455, 1× RTX PRO 6000, bf16, 40 steps + full val, both ECE variants + 5-sample test)
- Both variants run end to end. 706 train / 88 val samples. Steady state ~0.35–0.46 s/it at bs2 (still warming up), val 47 s.
- out>0 rises from 0.36 to 0.58 in 40 steps, so the ReLU head is not dead. NegFrac on test = 0.
- ECE magnitudes on the loss: legacy ~0.7–0.8 (constant, no gradient), eq2 ~0.08–0.09.
- Estimate for fp32: 353 steps × ~0.4 s ≈ 2.5 min/epoch + ~0.8 min val every 2 epochs → **≤ ~6 h for 120 epochs** per run, less with early stopping.

### 10e. Re-test of the old 256³ model with fp32 metrics (fix A2)
- Job 53530457 ran out of memory after 8 test samples (`Tried to allocate 36 GiB … 35 GiB reserved but unallocated` = fragmentation;
  the new `-sw_batch_size 4` default also stacks 4 × 256³ windows). The first 8 samples looked normal (SSIM 0.73–0.85, montage accuracy
  0 % on F3F4 / 100 % on C3Fp2: the BN problem, NegFrac 0.10–0.72).
- Fix: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in `slurm/test.sbatch` and `slurm/train128.sbatch`; `test.sbatch` now passes
  `-sw_batch_size 1` (at 256³ there is only one window). Resubmitted as job 53532390 (forward bf16 as trained, metrics fp32, `-no_save`).

### 10f. Submitted runs
| Job | Run | Command | Output |
|---|---|---|---|
| 53532388 | A: original ECE (L1 + CE) | `sbatch --job-name=tdcs_p128_legacy slurm/train128.sbatch -ece legacy -save_path Models/p128_ece_legacy.pth` | `logs/tdcs_p128_legacy_53532388.out` |
| 53532389 | B: Eq. 2 ECE | `sbatch --job-name=tdcs_p128_eq2 slurm/train128.sbatch -ece eq2 -save_path Models/p128_ece_eq2.pth` | `logs/tdcs_p128_eq2_53532389.out` |
| 53532390 | re-test old 256³ model | `sbatch slurm/test.sbatch -no_save` | `logs/tdcs_test_53532390.out` |

Each run: 1 RTX PRO 6000, 8 CPU, 64 GB (3 GPUs total while all three run). Resume a timed-out run with `-resume Models/<name>_last.pth`.
Test after training (`test.sbatch` hard-codes `-x 256`; override): 
`sbatch slurm/test.sbatch -x 128 -y 128 -z 128 -save_path Models/p128_ece_eq2.pth -results_path p128_ece_eq2` (same for legacy).

### 10g. Why fp32 (Q&A, 2026-11-30)
- **What did the original code use?** fp32. `git show b689107:train.py` / `test.py` have no `autocast`, `GradScaler`, `.half()` or bf16.
  bf16 was introduced by the rework only because 256³ fp32 does not fit on any GPU here (3b).
- **Which is better here?** fp32. At 128³ it fits easily (38.5 of 96 GiB) and is only ~18 % slower. bf16 has ~3 significant digits,
  which already distorted SSIM (A2) and is a risk for small E-field errors (MAE ~0.03) and for the binned ECE. fp32 also removes one
  difference from the paper/original setup.
- TF32: the rework had set `torch.backends.cuda.matmul.allow_tf32 = True` unconditionally, so even `-amp none` ran the attention
  matmuls in TF32 (10-bit mantissa). Now it is on only with AMP. cuDNN conv TF32 stays on (PyTorch default, as in the original).
- The re-test of the old 256³ model (job 53532390) keeps the forward pass in bf16 (as trained; fp32 at 256³ would need ~2× the
  activation memory) and computes the metrics in fp32.

### 10h. Files changed for this section (all uncommitted, on top of `aa0a382`)
- `utils.py`: `EXCLUDE` (3 empty labels), `label_clip`, `-aug paper` (`AUG_PROB`, `SHIFT_OFFSET`, `LR_AXIS`), `MultiModel(head=…, montage_norm=…)`,
  `reg_ece_eq2` / `reg_ece_legacy` / `reg_ece_unweighted` in `ECE_FUNCS`, `create_test_dataloader(label_clip, exclude)`.
- `train.py`: flags `-ece`, `-head`, `-montage_norm`, `-aug`, `-label_clip`, `-patience`; default crop 128³; `-sw_batch_size 4`;
  model config saved in the checkpoint; TF32 matmul off with `-amp none`.
- `test.py`: reads config from the checkpoint, forward under autocast, metrics in fp32, all three ECEs + NegFrac, `-limit`, `-include_empty`.
- `slurm/train128.sbatch` (new): 128³, bs2, `-amp none`, 1 GPU, 3 days, `expandable_segments`.
- `slurm/test.sbatch`: `expandable_segments`, `-sw_batch_size 1`.
- `logs/ece_variants.py` (new): checks of the ECE ports against the original numpy code.
- Backups of the pre-edit `utils.py`/`train.py`/`test.py` were in a session scratchpad that has since been cleared; use `git diff` instead.

### 10i. Status and remaining steps (as of 2026-11-30, end of day)
- Jobs 53532388 (A), 53532389 (B), 53532390 (re-test) submitted, pending on `hpg-rtx6000` (Priority). No results yet.
- Monitor: `squeue -u $USER`; `grep -E 'Epoch \[|Early|Best' logs/tdcs_p128_*_5353238[89].out`.
- When done:
  1. Record the re-test (job 53532390) results next to 7b: fp32 SSIM vs the bf16 value 0.744, n=87.
  2. Test A and B (commands in 10f; pass `-x 128 -y 128 -z 128` because `test.sbatch` hard-codes 256).
  3. Results table: paper / old 256³ (fp32 metrics) / A legacy / B eq2, with MAE, MSE, SSIM, all three ECEs, MSCR, montage accuracy, NegFrac, best epoch.
  4. Commit the code + notes.
  5. Optional: L_MAE-only ablation (`-w_class 0 -w_ece 0`), and a 256³ run with the same fixes if the 128³ runs lose to the old 256³ model.

| Model | MAE | MSE | SSIM | ECE_eq2 | ECE_legacy | MSCR | Acc | Best ep. |
|---|---|---|---|---|---|---|---|---|
| Paper (Table 1, full loss) | 0.0384 | 0.0275 | 0.7275 | | | | | |
| Old 256³ (job 52782720), fp32 metrics, n=87 | 0.03437 | 0.02617 | 0.74305 | 0.01801 | 0.47351 | 0.06524 | 49.4 % | 48 |
| A: 128³ legacy ECE (job 53650849), fp32, n=87 | 0.02971 | 0.02523 | 0.81431 | 0.01641 | 0.47315 | 0.06258 | 100 % | 112 |
| B: 128³ Eq. 2 ECE (job 53650850), fp32, n=87 | 0.03143 | 0.02288 | 0.80102 | 0.00863 | 0.53376 | 0.05617 | 100 % | 108 |

### 10j. Progress check (2026-11-30 12:07)
**Re-test of the old 256³ model (job 53532390, 4 min, bf16 forward, fp32 metrics, n=87, empty test label excluded):**

| Split | MAE | MSE | SSIM | ECE_eq2 | ECE_legacy | ECE_unweighted | MSCR | Acc | NegFrac |
|---|---|---|---|---|---|---|---|---|---|
| All (87) | 0.03437 | 0.02617 | 0.74305 | 0.01801 | 0.47351 | 0.49005 | 0.06524 | 49.4 % | 0.345 |
| Old (45) | 0.02336 | 0.01784 | 0.80408 | 0.01132 | 0.61037 | 0.63876 | 0.07014 | 48.9 % | 0.434 |
| Young (42) | 0.04616 | 0.03509 | 0.67767 | 0.02518 | 0.32688 | 0.33071 | 0.06000 | 50.0 % | 0.249 |

- fp32 metrics barely change the 7b numbers (7b was n=88 incl. the empty label, bf16 metrics: MAE 0.0342 / MSE 0.0259 / SSIM 0.744).
  So A2 (bf16 SSIM) was not material. The model still beats the paper (0.0384 / 0.0275 / 0.7275).
- Montage accuracy 49.4 % in eval mode confirms A1 (BatchNorm at batch 1). 34 % of voxels are predicted negative (no output activation).

**Runs A/B (started 11:57 on separate nodes):** 0.32 s/it fp32, ~112 s/epoch train + 109 s val every 2 epochs ≈ 2.8 min/epoch
→ about 5.6 h for 120 epochs (≈ 17:30) unless early stopping fires.

| Epoch 2 val MAE | A legacy | B eq2 |
|---|---|---|
| | 0.05692 | 0.05842 |

**Warning, run A: the ReLU head is going quiet.** The share of output voxels > 0 (`out>0`) in A fell 0.60 → 0.31 → 0.12 → **0.06** over steps
140–1280 (epoch 4), while B holds at 0.30–0.39. Labels are > 0 in 20–55 % of voxels (checked on 6 cached train labels), so A now
predicts 0 for most of the head. A's train L1 is still close to B's (0.095 vs 0.091), because predicting 0 for a small field costs little L1.
With a single-channel ReLU output, voxels with negative pre-activation get no gradient, so this can lock in (dying ReLU, see 10a
reference 2005.06195). B's Eq. 2 term seems to keep the output positive. To check at the next look: if A's `out>0` stays ≲ 0.1 and its
val MAE falls behind B's, the A/B comparison is confounded by the head. Options then: restart A (and, for fairness, B) with a softplus
output head (not implemented yet; `-head conv1` exists but allows negative output).


### 10k. Epoch-10 check (2026-11-30 12:26): run A recovered, both runs continue
| Val MAE | ep 2 | ep 4 | ep 6 | ep 8 | ep 10 |
|---|---|---|---|---|---|
| A legacy | 0.05692 | | 0.04856 | 0.04770 | 0.04583 |
| B eq2 | 0.05842 | | 0.04730 | 0.04589 | 0.04561 |
- **A's `out>0` dip was transient:** 0.06 at step ~1280 (epoch 4) → 0.17–0.24 (epoch 9) → 0.30–0.45 at step 3560 (epoch 10), now in line
  with B (0.28–0.38) and the 20–55 % label coverage. The ReLU head is not dead. Decision: **no restart, no softplus;** both keep the
  ReLU head, so A vs B still differ only in the ECE term.
- Val MAE is nearly identical (0.0458 vs 0.0456), both still improving. CE ≈ 0 in both since ~epoch 4 (the InstanceNorm classifier learns
  the montage; eval-mode accuracy will be checked at test time).
- Still well above the old 256³ model's test MAE (0.034) at epoch 10; the old run's best was epoch 48. ETA for 120 epochs ≈ 17:30.

### 10l. Epoch-38 check (2026-11-30 13:43): both runs healthy, A ahead
| Val MAE | ep 18 | ep 20 | ep 24 | ep 28 | ep 32 | ep 34 | ep 36 | ep 38 | best |
|---|---|---|---|---|---|---|---|---|---|
| A legacy | 0.03587 | 0.03450 | 0.03342 | 0.03278 | 0.03235 | 0.03278 | 0.03216 | 0.03233 | **0.03216** (ep 36) |
| B eq2 | 0.03549 | 0.03515 | 0.03668 | 0.03569 | 0.03433 | 0.03385 | 0.03493 | 0.03517 | 0.03385 (ep 34) |
- Both dropped sharply at epoch 18. A improves steadily; B is noisier (4 non-improving checks at ep 22–28) and ~0.002 behind.
- No NaN/errors. `out>0` is 0.62–0.75 in both. **Not leakage:** `out>0` is measured on random 128³ train crops, which are mostly head;
  label>0 in such crops is 0.68 on average (p10 0.38, p90 0.96; 10 cached train labels × 20 crops) vs 0.35 over full 256³ volumes.
  The earlier "20–55 %" reference was full-volume coverage, so the comparison was not like-for-like.
- Original code (commit 4551944) never zeroed small outputs: 1×1×1 conv head with no activation, no threshold, no brain mask; raw
  output was used for metrics and saved. Labels were only clipped from above (ThresholdIntensityd at 3.0). The old 256³ model
  (conv1 head) predicts 34.5 % of test voxels negative (10j NegFrac); the current ReLU head is the only thing producing exact zeros.
- Pace unchanged (~2.7 min/epoch) → 120 epochs ≈ 17:20 unless early stopping fires (patience 15 val checks = 30 epochs).

### 10k. Training finished; tests submitted (2026-12-01)
- A (53532388) and B (53532389) both COMPLETED, 5.5 h each, ran all 120 epochs (early stopping never fired).
  - A legacy: best val MAE 0.02989 at epoch 112. B eq2: best val MAE 0.03153 at epoch 108.
  - Final train step: A L1 0.0530 / ECE 0.370 (no grad); B L1 0.0565 / ECE 0.018. CE 0.0000 in both; out>0 ≈ 0.68–0.69.
- Test jobs (fp32 forward `-amp none`, `-sw_batch_size 4`, 128³ sliding window):
  - 53650849 `tdcs_test_p128_legacy` → `Results/p128_ece_legacy`, `logs/tdcs_test_p128_legacy_53650849.out`
  - 53650850 `tdcs_test_p128_eq2` → `Results/p128_ece_eq2`, `logs/tdcs_test_p128_eq2_53650850.out`
- Test results (filled into the 10i table). Old/Young split: A MAE 0.01825/0.04197, SSIM 0.8923/0.7307; B MAE 0.01959/0.04411,
  SSIM 0.8832/0.7130. Montage accuracy 100 % and NegFrac 0 for both (InstanceNorm + ReLU head fixes confirmed).
  A beats B on MAE/SSIM; B wins on MSE, ECE_eq2 (≈half) and MSCR. Both beat the paper and the old 256³ model on MAE, MSE and SSIM.

### 10l. Full comparison with the paper (Tables 1 and 2), test n=87 (Old 45 / Young 42)
| Group | Model | MAE | MSE | SSIM | ECE (paper) / ECE_eq2 (ours) |
|---|---|---|---|---|---|
| All | Paper (Table 1) | 0.03836 | 0.02754 | 0.7275 | 0.04823 |
| All | Old 256³ | 0.03437 | 0.02617 | 0.7431 | 0.01801 |
| All | A legacy | **0.02971** | 0.02523 | **0.8143** | 0.01641 |
| All | B eq2 | 0.03143 | **0.02288** | 0.8010 | **0.00863** |
| Old | Paper (Table 2) | 0.02408 | 0.01885 | 0.8208 | 0.02821 |
| Old | Old 256³ | 0.02336 | 0.01784 | 0.8041 | 0.01132 |
| Old | A legacy | **0.01825** | 0.01677 | **0.8923** | 0.00931 |
| Old | B eq2 | 0.01959 | **0.01511** | 0.8832 | **0.00478** |
| Young (HCP) | Paper (Table 2) | 0.05401 | 0.03706 | 0.6254 | 0.07017 |
| Young (HCP) | Old 256³ | 0.04616 | 0.03509 | 0.6777 | 0.02518 |
| Young (HCP) | A legacy | **0.04197** | 0.03430 | **0.7307** | 0.02401 |
| Young (HCP) | B eq2 | 0.04411 | **0.03120** | 0.7130 | **0.01276** |
- A and B beat the paper on MAE, MSE and SSIM in all three groups. Old-group SSIM (the one metric the old 256³ model lost, 0.804 vs 0.821) is now 0.89.
- ECE is not comparable (8c): the paper's ECE exceeds MAE, which Eq. 2 as printed cannot. Our ECE_eq2 keeps the paper's Old < Young ordering.

### 10m. Defaults changed (2026-12-01)
- `train.py -ece` default is now `legacy` (A: best test MAE/SSIM). `eq2` and `unweighted` remain available.
- `slurm/test.sbatch` now defaults to `Models/p128_ece_legacy.pth`, 128³ window, `-sw_batch_size 4`, `-amp none`. Old 256³ model command is in its header.

---

## 11. Foundations: tests, configs, machine-readable results, report figures (2026-12-14)

Branch `chore/foundations`. No model or loss change: with default flags, one training step on a synthetic cache gives
the same L1/CE/ECE and val MAE as `main` (checked with seed 0, 96³, 1 batch).

### 11a. What was added
| File | What |
|---|---|
| `utils.py` | `parse_args_with_config` (`-config` YAML/JSON = flag defaults; explicit flags win; unknown keys and invalid choices are errors), `cohort(shape)`, `error_diagnostics` + `LABEL_BIN_EDGES` |
| `configs/p128_ece_legacy.yaml`, `configs/p128_ece_eq2.yaml` | runs A and B (§10). A's config equals the defaults plus `-amp none` (verified in `tests/test_config.py`) |
| `train.py` | `<save_path stem>_history.csv`: per-epoch train L1/CE/ECE/total/out>0 (rank 0), val MAE, lr, epoch time |
| `test.py` | `Results/<name>/per_sample.csv`, `binned.csv`, `summary.json` (also with `-no_save`). The printed metrics are unchanged |
| `tests/` + `pytest.ini` | 24 fast CPU tests: dataset/EXCLUDE/montage vector, L/R flip only for F3F4, metric hand cases, model shapes, config, preprocess padding crop, report. `pytest -m slow` runs the e2e micro-run: train → resume → test → report → slices, about 3 min on CPU |
| `experiments/scripts/tdcs_report.py` | tables, paired subject-level bootstrap CI + Wilcoxon, figures R1–R3 and D1–D4, `summary.md` with a "where to improve next" section |
| `experiments/scripts/slice_panels.py` | R4: T1 / ROAST / prediction / \|error\| for the best, median and worst sample per cohort (needs the cache and the saved NIfTIs, so it runs on HPG) |
| `slurm/analyze.sbatch` | CPU job running both scripts |
| `experiments/results.csv` | registry, seeded with the A/B seed-0 rows from §10l |
| `experiments/00-baseline-seeds.md` | spec and job plan: seeds 1, 2 for A and B, re-test of seed 0, report (≈ 23 GPU-h). **Status: proposed** |
| `requirements-analysis.txt` | pyyaml, pytest, matplotlib, scipy (not needed for train/test) |

### 11b. New per-sample diagnostics (test CSVs only; not paper metrics)
- `MAE_mask`: MAE over voxels with label > 1e-6.
- `p99_label`, `p99_pred`, `p99_relerr`: robust peak \|J\| inside the head, and the relative error of the predicted peak.
- `hotspot_err_share`: share of the total \|error\| in the top 1 % of label voxels.
- `binned.csv`: voxel count, MAE and mean bias per true-\|J\| bin (edges 0, 1e-6, 0.05, 0.1, 0.2, 0.4, 0.8, 3).

### 11c. Findings while testing
- **Minimum crop is 96³.** The montage EfficientNet downsamples by 64, and InstanceNorm raises an error on a 1-voxel map
  (64³ fails). SwinUNETR alone needs ≥ 64³. `test.py` centre-crops the input for the classifier without padding, so volumes
  must also be ≥ the ROI. Real volumes are ≥ 256³, so this does not affect HPG runs.
- A 128³ CPU forward pass takes ~2 min on the 8 GB Mac. Local tests use 96³ with `feature_size 12`.
- The L4 smoke test must use `-amp bf16 -batch_size 1`: fp32 bs2 at 128³ needs 38.5 GiB (§10b).

### 11d. Next
Run `experiments/00-baseline-seeds.md` on HPG (user approval for each sbatch). Then pick the first method experiment from
the D-figures. Candidates: cohort gap → harmonization/augmentation; error share by magnitude → weighted or physics loss;
the learning curve → schedule.

---

## 12. Montage-conflict experiments: specs 01–04 and the D5 diagnostic (2026-12-14)

**Input (external, single run).** A lab colleague trained a variant with separate decoders per montage on a copy of
main. Its test output (same test.py, n=87): All MAE 0.02885 / SSIM 0.8313, Old 0.01783 / 0.9048, Young 0.04066 / 0.7526,
vs A 0.02971 / 0.8143 (−2.9 % MAE). The colleague's ±3 % perturbation plot of shared head/output parameters shows opposite effects for the two montages: −3 %
helps F3-F4 and hurts C3-Fp2, +3 % the reverse. Effects are about 1–2 × 10⁻⁴ MAE and nearly antisymmetric.

**Reading.** Opposite per-task sensitivities are expected at the optimum of any shared multi-task loss, so the plot
alone does not prove the shared decoder is the problem. The antisymmetric pattern under weight scaling does suggest a
**montage-specific amplitude** error (F3-F4 too high, C3-Fp2 too low). The current head can add a per-montage offset
(through the one-hot channels into the conv) but not a per-montage gain.

**Decision (user, 2026-12-14).** Do not use the colleague's code. Re-implement independently, reproduce or beat the
numbers above. Specs written (all `proposed`), in increasing capacity:
01 post-hoc per-montage scale (no training) → 02 learned per-montage gain → 03 FiLM decoder → 04 per-montage decoders.
Overview and order: `experiments/README.md`.

**D5 diagnostic added.**
- `error_diagnostics` now also returns `scale_ratio` = sum(pred)/sum(label) inside the head.
- `tdcs_report.py` draws `D5_montage_amplitude.png`: the scale ratio by montage × cohort, and mean bias per true-|J| bin by montage.
- `summary.md` reports the median ratio per montage.
- Re-testing seed 0 (part of 00) gives D5 for A without any training.

---

## 13. Experiments 01–04 implemented; GPU guidance from the HiPerGator docs (2026-12-14)

**Code** (branch `chore/foundations`). All flags default to the original model, and checkpoint keys are unchanged.
| Exp | Flag / script | Implementation | Extra params (f=24) |
|---|---|---|---|
| 01 | `test.py -split Val`, `-montage_scale`; `experiments/scripts/fit_montage_scale.py` | exact MAE-optimal gain per montage on Val = p-weighted median of t/p (histogram, 5e-4 bins), subject-bootstrap CI | 0 |
| 02 | `-montage_scale_param exp` | `out · exp(a_m)` after the head, a = 0 at init, no weight decay on a; history CSV logs exp(a_m) | 2 |
| 03 | `-montage_cond film` | `swin_encode`/`swin_decode` split of MONAI's forward; zero-init `Linear(2→2C)` FiLM after decoder5..1 | 2,304 |
| 04 | `-decoder per_montage` | shared swinViT + encoders; montage 0 uses the backbone decoder, montage 1 a fresh `decoder5..out` + head; batch routed by montage; DDP `find_unused_parameters` set automatically | 4,899,485 |

The FiLM count in the spec was first written as 4.5k; the decoder blocks output 8f, 4f, 2f, f, f channels, so it is 2,304.

**Tests.** `tests/test_montage_variants.py` (12):
- refactored encode/decode = MONAI forward;
- gain and FiLM are the identity at init;
- per-sample gain, including the sliding-window broadcast;
- no weight decay on the gain;
- FiLM receives gradient and becomes montage-dependent;
- per-montage: mixed batch = single samples, decoders isolated, independent init, routing;
- the fitted scale recovers known gains 0.9 / 1.1;
- `-montage_scale` parsing.

The slow e2e test now trains each variant for 1 batch, re-tests it from its checkpoint args, and runs the 01 chain (Val → fit → scaled Test).

**GPU guidance (UFIT-RC docs, checked 2026-12-14).**
- L4: `hpg-turin`, 3 per node, 24 GB, 4 cores reserved per GPU, 14 d max.
- RTX PRO 6000: `hpg-rtx6000`, 8 per node, 96 GB, 16 cores per GPU, GRES type `rtx-pro-6000`.
- B200: `hpg-b200`.
- `--gpus=` hides use from `slurmInfo`; `--gres=gpu:TYPE:N` reports it.

**Decision (user, 2026-12-14):** train on multiple L4s or the RTX PRO 6000s. New `slurm/train_l4.sbatch` runs DDP on N L4s with batch 1 per GPU (2 L4 = global batch 2). Every arm of a comparison must use the same GPU setup (see `.claude/skills/hpg-slurm`, `experiments/README.md`).
