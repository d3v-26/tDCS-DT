#!/bin/bash
#SBATCH --job-name=tdcs_test
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang
#SBATCH --partition=hpg-rtx6000
#SBATCH --nodes=1
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Evaluate a trained model on the Test split. Default: 128^3 legacy-ECE model (NOTES 10l), fp32 forward.
# Old 256^3 model: sbatch slurm/test.sbatch -x 256 -y 256 -z 256 -sw_batch_size 1 -amp bf16 -save_path Models/best_model.pth -results_path best_model
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$SLURM_SUBMIT_DIR/envs/tdcs/bin/python}
nvidia-smi
$PY test.py -root_dir cache -x 128 -y 128 -z 128 -sw_batch_size 4 -amp none -save_path Models/p128_ece_legacy.pth -results_path p128_ece_legacy "$@"
