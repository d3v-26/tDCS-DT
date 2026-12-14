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
| Use | Partition | GPU flag | Typical |
|---|---|---|---|
| Smoke tests, small jobs | `hpg-turin` | `--gpus=l4:1` (22 GB) | 45 min, 6 CPU, 48 GB. 256³ OOMs on L4; use 128³ |
| Training / test | `hpg-rtx6000` | `--gpus=rtx_pro_6000:N` (96 GB) | 128³ fp32 bs2 on 1 GPU, ~3 d limit; test 1 GPU ~5 min |
| CPU (preprocess, analysis) | `hpg-default,hpg-milan,hpg-turin` | none | 16 CPU, 96 GB |
| B200 | | | usually 100% busy; do not plan on it |

- Env: `envs/tdcs` (uv venv, Python 3.12, torch 2.14.1+cu130, MONAI 1.6.1). In sbatch: `PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}`.
- `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Multi-GPU: `$PY -m torch.distributed.run --standalone --nproc_per_node=$NGPU train.py ...`. The global batch is `batch_size × GPUs`. Re-check lr when you change it.
- Logs: `#SBATCH --output=logs/%x_%j.out`.

## Templates in `slurm/`
- `preprocess.sbatch`, `train.sbatch` (DDP, 256³), `train128.sbatch` (paper setup, 1 GPU), `test.sbatch` (128³ default; extra args pass through `"$@"`).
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
