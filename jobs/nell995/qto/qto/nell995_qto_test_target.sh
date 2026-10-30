#!/bin/bash
#SBATCH --job-name=nell995_qto_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=30:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate score
python -m score.qto.query \
--data_path data/nell-betae \
--kbc_path checkpoints/nell-betae/nell-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.0/model.pt \
--fraction 10 \
--thrshd 0.0002 \
--neg_scale 6 \
--do_test \
--reranker default \
--preference mixed \
--preference_mode target \
--wandb \
--notes "QTO NELL995 target"
