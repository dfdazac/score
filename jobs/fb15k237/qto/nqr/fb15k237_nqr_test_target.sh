#!/bin/bash
#SBATCH --job-name=fb15k237_nqr_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=10:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate score
python -m score.qto.query \
--data_path data/fb15k237-betae \
--kbc_path checkpoints/fb15k237-betae/fb15k237-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W4.0/model.pt \
--fraction 10 \
--thrshd 0.0002 \
--neg_scale 3 \
--do_test \
--preference mixed \
--preference_mode target \
--reranker nqr \
--num_layers 1 \
--preference_embedding selfattn \
--checkpoint results/nqr/fb15k237-betae_10_0.0002_nqr_0.0001_mixed_1746202310_501pfy42/501pfy42-model.pt \
--wandb \
--notes "Best NQR, FB15k237"
