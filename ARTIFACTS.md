# Analysis artifacts and reproduction

Git contains source, configs, job scripts, reproduction commands, and the
machine-readable [manifest](analysis/artifacts.json). Datasets, checkpoints,
saved results, generated figures, and embedding summaries are supplied
separately through Zenodo. The four original ULTRA/UltraQuery weights under
`score/ultraquery/ckpts/` remain bundled in Git and do not need a separate
download. Their manifest records use `distribution: git`; other files use
Zenodo unless stated otherwise. The deposit URL/DOI is **to verify**; the manifest's
`zenodo_record` is intentionally null until a record exists.

All manifest paths are relative to the repository root. Each `files` entry
records a byte size, SHA-256, and role. Each `analyses` entry names the exact
input files, script arguments, and expected outputs. The `plots` entries also
preserve method labels, result paths, and rendering options.

## Deposit layout

| Artifact | Contents and placement after download |
| --- | --- |
| `data/fb15k237.tar.zst` | Top-level `fb15k237-betae/`; extract into `data/`. Includes annotated and v3 test sessions. |
| `data/hetionet.tar.zst` | Top-level `hetionet/`; extract into `data/`. |
| `data/nell995.tar.zst` | Top-level `nell-betae/`; extract into `data/`. |
| Checkpoint files | Place external weights at their exact manifest paths, including GNN-QE weights inside `score/`. The original ULTRA/UltraQuery weights are already tracked in Git. |
| Checkpoint `.pt.tar.gz` archives | Each contains only its original weight basename. Extract into the archive's `extract_to` directory, alongside the archive. |
| Analysis input files | Preserve the complete `results/<run>/...` paths listed under `analysis_input` in the manifest. If bundled, the bundle must contain paths starting with `results/` and be extracted into the repository root. No analysis-input bundle has been created by this change. |
| Generated outputs | Preserve the paths of `generated_output` records for the reference figures and embedding summaries. These are optional when rerunning analyses from inputs. |

For example, run from the repository root:

```bash
tar --zstd -xf data/fb15k237.tar.zst -C data
tar -xzf checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1/model.pt.tar.gz \
  -C checkpoints/hetionet/hetionet_ComplEx_Rank1000_RegN3_Lmbda0.05_W0.1
```

The checkpoint archives remain compressed until explicitly extracted. Repeating
extraction can overwrite existing files, so extract only when restoring the
deposited version. Analysis reproduction itself needs the result artifacts,
not datasets, checkpoints, or neural adjacency caches.

## Run analyses

Use the single uv project environment described in README.md. Analysis and
experiment dependencies share `pyproject.toml` and `uv.lock`; there is no separate
analysis environment or requirements file. The runner uses a noninteractive
Matplotlib backend and defaults to `output/analysis/`, leaving reference artifacts
intact.

```bash
uv sync --locked
```

```bash
# Discover the exact available task names and outputs.
uv run --locked python analysis/reproduce.py --list

# Check every analysis input against its recorded size and SHA-256.
uv run --locked python analysis/reproduce.py all --check-inputs --verify

# Reproduce everything, or select named tasks.
uv run --locked python analysis/reproduce.py all
uv run --locked python analysis/reproduce.py tables timing multi_variable
uv run --locked python analysis/reproduce.py fb15k237_noise_robustness
uv run --locked python analysis/reproduce.py fb15k237_target_base_model_delta
uv run --locked python analysis/reproduce.py embedding_2026-07-26_15-19-12
```

Use `--output-dir <directory>` to choose a different destination. The runner
checks paths and sizes before running; add `--verify` for SHA-256 checking too.
The manifest includes 15 comparison/robustness plots, four backbone-delta plots,
tables, timing, multi-variable analysis, and four embedding-analysis settings.
The latter settings come from the saved `analysis_metadata.json` files;
their source paths have been converted from absolute paths to repository-relative
paths. Embedding outputs get a new timestamped child directory on each run.
The current script also writes precision distributions for recipes whose older
outputs predated that feature, so regenerated files need not be byte-identical
to historical outputs.

Verification of this snapshot completed all 26 tasks, checked SHA-256 for all
71 unique analysis inputs, and numerically reproduced the nine existing
embedding-summary CSVs in the single uv environment. The text and numeric labels
of all 20 regenerated PDFs also matched the earlier analysis environment.
Reference PDFs remain unchanged; output PDF bytes can
differ across runs due to metadata and environment differences.

Individual scripts remain usable:

```bash
uv run --locked python analysis/plots.py --list
uv run --locked python analysis/plots.py --plots fb15k237_noise_robustness --output-dir output/robustness
uv run --locked python analysis/plots.py --plots all --check-inputs
uv run --locked python analysis/plots_base_model_study.py --dataset FB15K-237 --mode full \
  --output-dir output/base-model-study
uv run --locked python analysis/generate_timing_table.py --output-file output/timing.tex
uv run --locked python analysis/multi_variable_query_analysis.py --output-dir output/multi-variable
```

Direct `plots.py` execution still defaults to the three target comparisons.
Plots are selected by name rather than by uncommenting code.

## Historical naming and exclusions

The old reference `plots-rebuttal/fb15k237_full_comparison.pdf` contains the
noise-robustness figure. Its unambiguous replacement is
`fb15k237_noise_robustness.pdf`; `fb15k237_full_comparison.pdf` now consistently
names the ordinary full-mode method comparison. Existing local reference PDFs
were preserved, not renamed or overwritten.

`neural_adj/` is regenerable from model weights and training graphs. WandB,
Snellius logs, and the plain FB15k checkpoint are not analysis dependencies.
The bundled ULTRA weights are listed for provenance, but current experiment jobs
use `ultraquery.pth`. Legacy ICEWS18/CQD artifacts and obsolete Git history are
outside this analysis deposit's scope.

Keep input hashes unchanged for this snapshot. If experiment results change,
update the manifest intentionally, along with affected recipes and provenance.
