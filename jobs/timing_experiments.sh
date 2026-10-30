#!/bin/bash
set -e

# Run from the repository root with the locked project environment.
cd "$(dirname "$0")/.."

# FB15k237
uv run --locked python -m score.qto.query --data_path data/fb15k237-betae --kbc_path checkpoints/fb15k237-betae/fb15k237-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W4.0/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker default --preference mixed --tasks 2p --profile_time

uv run --locked python -m score.qto.query --data_path data/fb15k237-betae --kbc_path checkpoints/fb15k237-betae/fb15k237-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W4.0/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker score --preference mixed --tasks 2p --profile_time

## Hetionet
uv run --locked python -m score.qto.query --data_path data/hetionet --kbc_path checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker default --preference mixed --tasks 2p --profile_time

uv run --locked python -m score.qto.query --data_path data/hetionet --kbc_path checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker score --preference mixed --tasks 2p --profile_time

# NELL995
uv run --locked python -m score.qto.query --data_path data/nell-betae --kbc_path checkpoints/nell-betae/nell-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.0/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker default --preference mixed --tasks 2p --profile_time

uv run --locked python -m score.qto.query --data_path data/nell-betae --kbc_path checkpoints/nell-betae/nell-betae_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.0/model.pt --fraction 10 --thrshd 0.0002 --neg_scale 3 --do_test --reranker score --preference mixed --tasks 2p --profile_time
