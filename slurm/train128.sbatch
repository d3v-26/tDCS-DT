#!/bin/bash
#SBATCH --job-name=tdcs_p128
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang
#SBATCH --partition=hpg-rtx6000
#SBATCH --nodes=1
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
# Paper-comparison runs (NOTES 10): 128^3 random crops, batch 2, 1 GPU, 128^3 sliding-window validation,
# head conv3relu, EfficientNet instance norm, labels clipped at 3, paper augmentation, 3 empty labels dropped.
# fp32 (-amp none, matmul TF32 off) like the original code.
# Pick the ECE variant (default legacy) and an output name:
#   sbatch slurm/train128.sbatch -ece legacy -save_path Models/p128_ece_legacy.pth
#   sbatch slurm/train128.sbatch -ece eq2    -save_path Models/p128_ece_eq2.pth
# Resume after a timeout: add  -resume Models/<name>_last.pth
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}
nvidia-smi
$PY train.py -root_dir cache -x 128 -y 128 -z 128 -batch_size 2 -amp none -num_workers $(( SLURM_CPUS_PER_TASK - 2 )) "$@"
