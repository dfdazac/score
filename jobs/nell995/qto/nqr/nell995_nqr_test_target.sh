#!/bin/bash
#SBATCH --job-name=nell_nqr_test_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=20:00:00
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
--preference mixed \
--preference_mode target \
--reranker nqr \
--num_layers 1 \
--preference_embedding selfattn \
--checkpoint results/nqr/nell-betae_10_0.0002_nqr_0.0001_mixed_target_1757335217_d8fwmwil/d8fwmwil-model.pt \
--wandb \
--notes "NQR NELL995 target test"
