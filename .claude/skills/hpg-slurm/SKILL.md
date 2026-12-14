---
name: hpg-slurm
description: How to run tDCS-DT jobs on UF HiPerGator - cluster rules, partitions/GPUs, environment, sbatch templates, submission approval, and monitoring. Use whenever preparing, submitting, monitoring or debugging a SLURM job, or when anything needs a GPU or the real data.
---

# HiPerGator (HPG) workflow

## Hard rules
1. **No compute on login nodes.** Python that imports torch or reads data runs only inside `sbatch` / `srun`. Login nodes are only for editing, `git`, `ls`, and `squeue`/`sacct`.
2. **Check load first:** `slurmInfo -u ruogu.fang` before submitting. Report free GPUs to the user.
3. **Every `sbatch` needs user approval.** Show the command, partition, GPU count, time limit and expected GPU-hours.
4. **Smoke test before every full run:** a short job on L4 with `-limit_batches`, few epochs and `-limit` in test.
5. Never `scancel` a job you did not submit in this session.
6. Real data and `cache/` live on the cluster only. The Mac copy is for code. CPU tests on the Mac use synthetic data.

## Connection
- The repo is edited on the Mac (`~/Desktop/smile-lab/tDCS-DT/tDCS-DT`). Jobs run from the HPG clone.
- Set these once in `.claude/settings.local.json` env (git-ignored) or ask the user:
  - `HPG_HOST`: ssh alias, e.g. `hpg`
  - `HPG_REPO`: path of the clone on HPG
- Sync code with git (commit on a branch → `ssh $HPG_HOST "cd $HPG_REPO && git fetch && git checkout <branch> && git pull"`), not rsync. That way every job maps to a commit. Record the commit hash for each job.
- If ssh is not set up (no key, Duo prompt), stop and give the user the command to run with `! <cmd>`.

## Resources (account/qos `ruogu.fang`)
Source: UFIT-RC docs, checked 2026-12-14: docs.rc.ufl.edu/resources/gpus, /scheduler/gpu_access, /scheduler/gpu_use,
/scheduler/partition_limits. Re-check them if a request is rejected.

| GPU | Partition | Per node | VRAM | CPU cores per GPU | GRES type | Max time |
|---|---|---|---|---|---|---|
| **L4** | `hpg-turin` (the default when a GPU is requested) | 3 | 24 GB | 4 (reserved) | `l4` | 14 d |
| **RTX PRO 6000** (Blackwell) | `hpg-rtx6000` | 8 | 96 GB | 16 | `rtx-pro-6000` | (not listed; our 3-day jobs ran) |
| B200 | `hpg-b200` | 8 | 180 GB | 14 | `b200` | 14 d; for jobs needing extreme VRAM, usually full |
| CPU only | `hpg-default,hpg-milan,hpg-turin` | – | – | – | – | 31 d (turin 14 d) |

**Use multiple L4 GPUs or the RTX PRO 6000 GPUs for training. Do not plan on B200.**
- **L4, multi-GPU (DDP):** `slurm/train_l4.sbatch` (`--gres=gpu:l4:2`, 8 CPU, batch 1 per GPU).
  - 2 L4s = global batch 2 = the 1× RTX bs2 setup.
  - At most 3 L4s per node. The script is single-node (`torchrun --standalone`), so it can use at most 3.
  - Each L4 has 24 GB. fp32 bs2 at 128³ needs 38.5 GiB (NOTES 10b), so it never fits one L4. fp32 bs1 must pass a smoke test first; if it OOMs, use `-amp bf16`.
  - Request ≥ 1 CPU core per GPU. 4 are reserved per L4, so `num_workers` ≈ 3 per GPU.
- **RTX PRO 6000:** `slurm/train128.sbatch` (1 GPU, fp32 bs2, as runs A/B) or `slurm/train.sbatch` (DDP, N GPUs).
  - 96 GB is enough for every config at 128³, and for 256³ at bs1.
  - The scripts use `--gpus=rtx_pro_6000:N`, which worked for our jobs. The docs spell the GRES type `rtx-pro-6000`; prefer that spelling in new scripts and confirm with `sinfo -p hpg-rtx6000 -o %G`.
- **Same setup for every arm of a comparison.** Baseline and candidates must use the same GPU type, GPU count, per-GPU batch and precision. A 2×L4 bs1 result is not paired with a 1×RTX bs2 baseline. Either re-run the baseline on the same setup, or keep the whole comparison on one setup. Record the setup in NOTES and in `experiments/results.csv` notes.
- **Request format:** `--gpus=N` hides GPU use from `slurmInfo`; `--gres=gpu:TYPE:N` reports it. New scripts use `--gres`. To override an existing script's `#SBATCH --gpus=...` from the command line, pass `--gpus=...` (overriding with `--gres` would add a second, conflicting request).
- Env: `envs/tdcs` (uv venv, Python 3.12, torch 2.14.1+cu130, MONAI 1.6.1). In sbatch: `PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}`. Analysis extras: `requirements-analysis.txt`.
- `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Multi-GPU launch: `$PY -m torch.distributed.run --standalone --nproc_per_node=$NGPU train.py ...`. With `-decoder per_montage`, DDP runs with `find_unused_parameters=True` (set automatically).
- Logs: `#SBATCH --output=logs/%x_%j.out`.

## Templates in `slurm/`
- `preprocess.sbatch`, `train.sbatch` (DDP on RTX, 256³), `train128.sbatch` (paper setup, 1 RTX), `train_l4.sbatch` (paper setup, DDP on N L4s), `test.sbatch` (128³ default; extra args pass through `"$@"`; on L4: `sbatch --partition=hpg-turin --gpus=l4:1 slurm/test.sbatch -sw_batch_size 1 ...`), `analyze.sbatch` (CPU report).
- `logs/smoke.sbatch`: a full smoke chain on 4 subjects (preprocess → train → resume → test).
- New experiment: copy the closest template and change `--job-name` to the experiment id. Pass flags with `"$@"`; do not hard-code new defaults into the template.

## Submit → monitor
```bash
ssh $HPG_HOST "cd $HPG_REPO && sbatch slurm/train128.sbatch -save_path Models/<exp_id>.pth -seed 0"
ssh $HPG_HOST "squeue -u \$USER"                       # state
ssh $HPG_HOST "sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode"
ssh $HPG_HOST "tail -n 30 $HPG_REPO/logs/<name>_<jobid>.out"
```
- Healthy training log: `data wait` well below `s/it`, `out>0` not collapsing to 0, and val MAE falling in the first ~10 epochs.
- Red flags: NaN loss, `out>0` at 0 or 1, montage CE stuck at ln 2 ≈ 0.693 (classifier at chance), OOM.
- `Models/<name>_last.pth` is written every epoch. Resume with `-resume Models/<name>_last.pth`.
- For long runs, check at fixed points (epoch 2, 10, then every ~24 h). Do not poll every minute.

## After the job
Record the job id, commit, command, wall time and outcome with the `notes-log` skill.
