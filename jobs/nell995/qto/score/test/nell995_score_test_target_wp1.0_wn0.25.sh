#!/bin/bash
#SBATCH --job-name=nell995_score_test_target_wp1.0_wn0.25
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=06:00:00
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
--wp 1.0 \
--wn 0.25 \
--reranker score \
--preference mixed \
--preference_mode target \
--wandb \
--notes "SCORE NELL995 target wp=1.0 wn=0.25"
