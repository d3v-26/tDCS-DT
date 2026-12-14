#!/bin/bash
#SBATCH --job-name=tdcs_l4
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --gres=gpu:l4:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
# Paper-setup training on N L4 GPUs (24 GB each, max 3 per hpg-turin node, 4 CPU cores reserved per GPU) with DDP.
# batch 1 per GPU, so 2 L4s = global batch 2 = the 1x RTX PRO 6000 bs2 setup of runs A/B (not bit-identical: different
# crop streams). fp32 bs1 at 128^3 must be checked in a smoke test first; if it OOMs add -amp bf16 to ALL arms of
# the comparison. Use the same GPU setup for every arm (baseline and candidates) of one comparison.
# --gres (not --gpus) so slurmInfo reports the GPU use (docs.rc.ufl.edu/scheduler/gpu_use).
#   sbatch slurm/train_l4.sbatch -config configs/p128_film.yaml -seed 0 -save_path Models/l4_film_s0.pth
#   3 GPUs: sbatch --gres=gpu:l4:3 --cpus-per-task=12 slurm/train_l4.sbatch ...  (global batch 3: re-check lr)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}
NGPU=${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)}
nvidia-smi
$PY -m torch.distributed.run --standalone --nproc_per_node=$NGPU train.py \
    -root_dir cache -x 128 -y 128 -z 128 -batch_size 1 -amp none \
    -num_workers $(( (SLURM_CPUS_PER_TASK - 1) / NGPU )) "$@"
