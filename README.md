# :dart: SCORE: Similarity-Constrained Reweighting for Query Answering

This repository implements **SCORE** (Similarity-Constrained Reweighting), a novel method for preference-aware complex query answering on knowledge graphs. SCORE leverages entity embeddings from knowledge graph completion models to rerank query results based on user preferences, using similarity-based evidence aggregation in the logit space.

To cite our work, please use the following citation:

```bibtex
@inproceedings{daza2026similarityconstrained,
  title     = {Similarity-Constrained Reweighting for Complex Query Answering on Knowledge Graphs},
  author    = {Daniel Daza and Alberto Bernardi and Luca Costabello and Christophe Gueret and Michael Cochez and M.C. Schut},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=tl0ouNjqqZ}
}
```

## Overview

SCORE addresses the problem of incorporating user preferences into complex query answering on knowledge graphs. Given a complex logical query and user feedback indicating preferred (positive) and non-preferred (negative) entities, SCORE reweights the initial query scores to better align with user preferences while preserving the overall ranking quality.

## Dataset Download

Datasets, checkpoints, and saved results are available on Zenodo:
[10.5281/zenodo.17201409](https://doi.org/10.5281/zenodo.17201409).

**Requirements**: Make sure you have `zstd` installed:
- Ubuntu/Debian: `sudo apt install zstd`
- macOS: `brew install zstd`

Run the following from the repository root:

```bash
Z=https://zenodo.org/records/17201409/files

# Datasets (extracted into data/)
for d in fb15k237 nell995 hetionet; do
  curl -L -o data/$d.tar.zst "$Z/$d.tar.zst?download=1"
  tar --zstd -xf data/$d.tar.zst -C data
done

# Model checkpoints, needed to run experiments
curl -L "$Z/checkpoints.tar?download=1" | tar -xf -
tar -xzf checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt.tar.gz \
  -C checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1

# Saved results, needed only to reproduce the tables and figures
curl -L "$Z/results.tar.zst?download=1" | tar --zstd -xf -
```

The record also contains `reference-outputs.tar.zst` with our reference analysis
outputs. See [ARTIFACTS.md](ARTIFACTS.md) for the full layout.

## Installation

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the environment:

```bash
uv sync
```

## Reproducing our experiments

### Similarity-constrained Complex Query Answering

We provide YAML configuration files with all the hyperparameters needed to reproduce our experiments. For example, to reproduce the **target-only** SimCQA experiment on FB15k237 with SCORE, run the following command:

```bash
uv run python -m score.qto.query --config configs/fb15k237/qto/score/test_target.yaml
```

To reproduce the **general** SimCQA experiment on FB15k237 with SCORE, run the following command:

```bash
uv run python -m score.qto.query --config configs/fb15k237/qto/score/test_full.yaml
```

We provide configs for all datasets and methods in the `configs/` folder. We run all experiments on a single NVIDIA A100 GPU with 40GB of memory.

QTO also supports the MeanCosine baseline on intermediate query variables. In
`full` preference mode, its update is passed through a sigmoid before it is
consumed by subsequent fuzzy-logic operators. For example:

```bash
uv run python -m score.qto.query \
  --config configs/fb15k237/qto/meancosine/test_full.yaml
```

Preference-noise robustness experiments can be run with `--noise-fraction`.
For each session, this reproducibly flips the requested fraction of feedback
labels before evaluating the interaction:

```bash
uv run python -m score.qto.query \
  --config configs/fb15k237/qto/score/test_full_noise_0.1.yaml
```

Use `--analyze-embeddings` during QTO validation or test evaluation to compare
the text-derived preference partitions with average-linkage cosine clusters of
the ComplEx entity embeddings, using real Hermitian cosine distance (the same
similarity geometry as SCORE). The analysis uses each session's full preference
set once and records the reranker's pairwise accuracy, nDCG, MRR, and Hits at
the final interaction step. It writes the joined per-session measurements to
`embedding_analysis_<split>_<preference>.csv` in the run's result directory.

Analyze the association between ComplEx cluster precision and final-step
reranker metrics overall and per query type with:

```bash
uv run python analysis/analyze_embedding_performance.py \
  results/<run>/embedding_analysis_test_mixed.csv \
  --output-dir analysis/embedding-performance
```

The script reports Pearson and Spearman correlations, raw p-values, and
Benjamini-Hochberg FDR-adjusted p-values. By default, FDR is adjusted across
all metrics and query types for each input file and correlation method; use
`--fdr-scope` to select another explicit testing family. It also writes
performance summaries grouped by query type and precision, plus a JSON record
of the analysis settings and input files. Each invocation creates a timestamped
subdirectory such as `analysis/embedding-performance/2026-07-26_14-30-00`;
input-file provenance is kept in its JSON metadata rather than repeated in the
CSV outputs. `precision_distribution.csv` reports the range, median,
interquartile and 10th--90th percentile intervals, and threshold fractions
overall and per query type. Use `--analysis-unit query` as a sensitivity check
when multiple preference sessions belong to the same logical query.

### Preference-session generation

Version 2 remains the default preference-session format. Generate it as before:

```bash
uv run python -m score generate data/fb15k237-betae
```

Version 3 creates joint preference sessions for the first two path variables
of 2p and 3p queries. It only processes those query types and writes
`<split>-sessions-v3.pkl`:

```bash
uv run python -m score generate \
  data/fb15k237-betae \
  --tasks 2p.3p \
  --splits test \
  --session_version 3 \
  --embedding_model dunzhang/stella_en_400M_v5

uv run python -m score describe \
  data/fb15k237-betae \
  --tasks 2p.3p \
  --splits test \
  --session_version 3
```

Each v3 query maps to at most `max_num_sessions` records. A record has this
schema, where positions `0` and `1` are the path variables `x` and `y`:

```python
{
    "preferences": {
        0: {"positive": [entity_id, ...], "negative": [entity_id, ...]},
        1: {"positive": [entity_id, ...], "negative": [entity_id, ...]},
    },
    "positive_answers": [entity_id, ...],  # strict preferred hard answers
    "negative_answers": [entity_id, ...],  # all other hard answers
}
```

The `y` partition is conditioned on the selected positive `x` cluster. A hard
answer is positive only when it has a binding through both positive partitions
and no binding that violates either partition.

### Supported Query Answering Backbones

In addition to QTO, this repository now includes SCORE integrations and ready-to-run configuration files for [GNN-QE](https://github.com/DeepGraphLearning/GNN-QE) and [UltraQuery](https://github.com/DeepGraphLearning/ULTRA). Corresponding experiment configs are available under `configs/` for the supported datasets and preference modes.

### Reproducing analyses from saved results

Restore the Zenodo analysis inputs at the paths in
[analysis/artifacts.json](analysis/artifacts.json), then run:

```bash
uv run python analysis/reproduce.py --list
uv run python analysis/reproduce.py all --check-inputs --verify
uv run python analysis/reproduce.py all
```

Outputs go to `output/analysis/`. Select individual tasks by name, for example
`uv run python analysis/reproduce.py fb15k237_noise_robustness tables`.
No datasets or checkpoints are needed to rerun these analyses from saved
results. The robustness figure has its own filename rather than overwriting
the regular FB15k237 full-mode comparison. See [ARTIFACTS.md](ARTIFACTS.md)
for individual script commands and the historical filename mapping.
