#!/bin/bash
#SBATCH --job-name=nell_nqr_train_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=40:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate score
python -m score.qto.query \
--data_path data/nell-betae \
--kbc_path checkpoints/nell-betae/nell-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.0/model.pt \
--fraction 10 \
--thrshd 0.0002 \
--neg_scale 6 \
--do_train \
--preference mixed \
--preference_mode target \
--tasks 1p \
--reranker nqr \
--lr 0.0001 \
--margin 0.1 \
--kl_weight 10 \
--num_layers 1 \
--activation relu \
--num_epochs 300 \
--preference_embedding selfattn \
--batch_size 128 \
--wandb \
--notes "NQR NELL995 target train"
