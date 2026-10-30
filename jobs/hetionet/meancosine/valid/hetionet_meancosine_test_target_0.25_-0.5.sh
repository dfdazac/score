#!/bin/bash
#SBATCH --job-name=hetionet_meancosine_valid_a0.25_b-0.5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=08:00:00
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1

source activate score
python -m score.qto.query \
--data_path data/hetionet \
--kbc_path checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt \
--fraction 10 \
--thrshd 0.001 \
--neg_scale 6 \
--do_valid \
--alpha 0.25 \
--beta -0.5 \
--reranker cosine_mean \
--preference mixed \
--preference_mode target \
--wandb \
--notes "MeanCosine Hetionet target a=0.25 b=-0.5"
