#!/bin/bash
#SBATCH --job-name=hetionet_nqr_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=20:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate score
python -m score.qto.query \
--data_path data/hetionet \
--kbc_path checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt \
--fraction 10 \
--thrshd 0.001 \
--neg_scale 6 \
--do_test \
--preference mixed \
--preference_mode target \
--reranker nqr \
--num_layers 1 \
--preference_embedding selfattn \
--checkpoint results/nqr/hetionet_10_0.001_nqr_0.0001_mixed_1746901991_gq8ortzq/gq8ortzq-model.pt \
--wandb \
--notes "NQR Hetionet target test"
