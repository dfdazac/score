#!/bin/bash
#SBATCH --job-name=fb15k237_gnnqe_train
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:01:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

module load 2024
module load CUDA/12.6.0

source activate score
export LD_LIBRARY_PATH="$HOME/.conda/envs/score/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="$EBROOTCUDA"
export CC=gcc
export CXX=g++
export TORCH_EXTENSIONS_DIR="${TMPDIR:-/scratch-local/$USER}/torch_extensions/${SLURM_JOB_ID:-$$}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

python -m score.gnnqe \
  --config configs/fb15k237/gnnqe/fb15k237_train.yaml \
  --gpus "[0]"
