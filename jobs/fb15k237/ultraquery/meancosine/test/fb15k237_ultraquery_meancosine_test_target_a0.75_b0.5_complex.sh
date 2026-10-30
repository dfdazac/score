#!/bin/bash
#SBATCH --job-name=fb15k237_ultraquery_meancosine_target_complex
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=30:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

module load 2024
module load CUDA/12.6.0

export LD_LIBRARY_PATH="$HOME/.conda/envs/scoreultra/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="$EBROOTCUDA"
export CC=gcc
export CXX=g++
export TORCH_EXTENSIONS_DIR="${TMPDIR:-/scratch-local/$USER}/torch_extensions/${SLURM_JOB_ID:-$$}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

conda run --no-capture-output -n scoreultra python -m score.ultraquery \
  --config configs/fb15k237/ultraquery/meancosine/test_target_complex.yaml \
  --checkpoint $HOME/score/score/ultraquery/ckpts/ultraquery.pth \
  --gpus "[0]"
