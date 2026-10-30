#!/bin/bash
#SBATCH --job-name=fb15k237_meancosine_test_full_a0.75_b0.5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=05:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate quack
python -m score.qto.query \
--data_path data/fb15k237-betae \
--kbc_path checkpoints/fb15k237-betae/fb15k237-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W4.0/model.pt \
--fraction 10 \
--thrshd 0.0002 \
--neg_scale 3 \
--do_test \
--alpha 0.75 \
--beta 0.5 \
--reranker cosine_mean \
--preference mixed \
--preference_mode full \
--wandb \
--notes "MeanCosine FB15k237 full test a=0.75 b=0.5"
