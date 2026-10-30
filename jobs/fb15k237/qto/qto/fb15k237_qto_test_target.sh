#!/bin/bash
#SBATCH --job-name=fb15k237_qto_target
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=30:00:00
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
--reranker default \
--preference mixed \
--preference_mode target \
--wandb \
--notes "QTO FB15k237 target"
