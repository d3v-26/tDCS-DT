---
name: tdcs-data-contract
description: Data layout, conventions and invariants of the tDCS-DT cache, montage encoding, label handling and valid augmentations. Use before touching preprocess.py, TDCSDataset, dataloaders, augmentation, montage conditioning, or any code that reads/writes T1 or E-field volumes.
---

# tDCS-DT data contract

Breaking any rule below silently corrupts training or metrics. If a change must break one, stop and ask the user, then record the decision in `NOTES_training.md`.

## Source data (HiPerGator only, never copied to the Mac)
- `tDCS_DT_data -> /blue/ruogu.fang/share/tDCS_DT/tDCS_DT` (git-ignored symlink). `Train/Val/Test`, each holding `T1/`, `J_F3F4/`, `J_C3Fp2/` NIfTIs and an id list (`train.npy`, `val.npy`, `test.npy`).
- Subjects: Train 354, Val 44, Test 44. Labels are ROAST E-field/current magnitude maps (`recipe {'F3',-2,'F4',2}` and C3-Fp2).
- Two cohorts, identified by shape:
  - **Old** (in-house): 256³, T1 `uint8`.
  - **Young** (HCP): 260×311×260, T1 `float32`.
  - Code identifies the group with `shape[1] == 256` → Old.
- `/orange/ruogu.fang/trials/ACT/tDCS_DT/tDCS_DT` is a byte-identical copy. It is not a source of fixed labels.

## Cache (`preprocess.py` → `cache/<Split>/`)
| File | Content |
|---|---|
| `<id>_T1.npy` | min-max scaled to [0,1] per volume, **float16** |
| `<id>_J_F3F4.npy`, `<id>_J_C3Fp2.npy` | label, float32 (or `-label_dtype float16`) |
| `<id>_affine.npy` | T1 affine. **Always** use it when saving predictions, never `np.eye(4)` |
| `ids.npy` | subjects that converted |

- Writes are atomic (tmp + `os.replace`). Re-running skips finished subjects. Keep both properties.
- **18 subjects have a padded `J_C3Fp2`** (280×331×280 vs 260×311×260; ROAST pads 10 voxels). `preprocess.py` fixes them with a symmetric 10-voxel centre crop (IoU 0.998). Any new label source must check that label shape equals T1 shape.

## Samples
- One sample = (subject, montage). `MONTAGES = ('F3F4', 'C3Fp2')`.
- One-hot vector shape `(2, 1)`: `[[1],[0]]` = F3F4, `[[0],[1]]` = C3Fp2. `montage` int 0/1 is the CE target.
- `EXCLUDE` (all-zero labels from failed ROAST runs): `101915_F3F4`, `103111_C3Fp2` (Train), `117166_C3Fp2` (Test). **Test n = 87** (Old 45, Young 42). Only `test.py -include_empty` gives n=88, and only for comparison with NOTES 7b.
- Train: random crop `(x,y,z)`, default 128³. Each crop dim must be divisible by 32 (SwinUNETR). Val/Test: full volume, batch 1, sliding window. Val must stay deterministic: no random crops.
- `label_clip=3.0` in train, val and test alike. Keep it consistent across splits.

## Augmentation: what is physically valid
- Intensity shift ±0.1, p=0.1 (paper). OK.
- **L/R flip (axis 0) only for F3-F4.** F3-F4 is mirror-symmetric (|J| is unchanged under polarity reversal). A flipped C3-Fp2 is a C4-Fp1 field, so the label would be wrong.
- No rot90, no flips on other axes. Those orientations never occur in the data (`-spatial_aug` exists only for reference).
- Any new augmentation must state why the label stays correct for **each** montage.

## Montage conditioning (if extended beyond 2 montages)
- `MultiModel.predict` concatenates the vector, broadcast over space, onto backbone features before the head. The EfficientNet classifier predicts the montage from the output map.
- A continuous encoding (electrode coordinates and currents) needs new ROAST runs. The data cost belongs to the user to decide. Do not invent labels.

## Checks for any data change
1. Shapes: T1 equals label for every sample.
2. The excluded set is unchanged, or the change is documented.
3. Value range: T1 in [0,1] (±0.1 after shift), label ≥ 0 and ≤ clip.
4. Old/Young counts per split are unchanged.
