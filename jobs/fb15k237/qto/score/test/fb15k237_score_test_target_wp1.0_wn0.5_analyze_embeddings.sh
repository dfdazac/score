#!/bin/bash
#SBATCH --job-name=fb15k237_score_target_embedding_analysis
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=05:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

module load 2024
module load CUDA/12.6.0
source activate quack
cd ~/score

python -m score.qto.query \
--data_path data/fb15k237-betae \
--kbc_path checkpoints/fb15k237-betae/fb15k237-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W4.0/model.pt \
--fraction 10 \
--thrshd 0.0002 \
--neg_scale 3 \
--do_test \
--wp 1.0 \
--wn 0.5 \
--reranker score \
--preference mixed \
--preference_mode target \
--analyze-embeddings \
--wandb \
--notes "SCORE FB15k237 target embedding analysis test wp=1.0 wn=0.5"
