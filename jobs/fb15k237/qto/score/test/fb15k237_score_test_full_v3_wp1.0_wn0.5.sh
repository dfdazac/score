#!/bin/bash
#SBATCH --job-name=fb15k237_score_full_v3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

module load 2024
module load CUDA/12.6.0
export PATH="$HOME/.local/bin:$PATH"
cd ~/score

uv run --locked python -m score.qto.query \
  --config configs/fb15k237/qto/score/test_full_v3.yaml
