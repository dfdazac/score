"""Test associations between embedding-cluster precision and reranker quality.

Input files are the ``embedding_analysis_<split>_<preference>.csv`` artifacts
written by ``python -m score.qto.query --analyze-embeddings``.  Every row is a
full preference session: its ``precision`` measurement is joined to reranker
metrics calculated at that session's final (largest) feedback prefix.

The script writes both correlation tests and descriptive summaries overall and
by query type.  Spearman is the default because these bounded metrics and the
cluster measurement need not have a linear relationship; Pearson is available
as a complementary linear-association check.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PERFORMANCE_METRICS = (
    "pairwise_accuracy",
    "mrr_hard",
    "hits@1_hard",
    "hits@3_hard",
    "hits@10_hard",
    "mrr_easy",
    "hits@1_easy",
    "hits@3_easy",
    "hits@10_easy",
    "ndcg@10",
    "ndcg@100",
)
CORRELATION_METHODS = ("spearman", "pearson")
RANGE_TOLERANCE = 1e-12
CSV_PROVENANCE_COLUMNS = ("source_file",)
PRECISION_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
PRECISION_THRESHOLDS = (0.50, 0.75)


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description=(
            "Test overall and query-type-specific associations between ComplEx "
            "cluster precision and final-step reranker performance."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "embedding-analysis CSV files or directories containing "
            "embedding_analysis_*.csv files"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/embedding-performance"),
        help="directory for the generated CSV and JSON summaries",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(PERFORMANCE_METRICS),
        help="performance columns to analyze (default: all reranker metrics)",
    )
    parser.add_argument(
        "--correlations",
        nargs="+",
        choices=CORRELATION_METHODS,
        default=list(CORRELATION_METHODS),
        help="correlation tests to run (default: spearman pearson)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Benjamini-Hochberg FDR significance threshold (default: 0.05)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=5,
        help="minimum complete observations required for a correlation (default: 5)",
    )
    parser.add_argument(
        "--analysis-unit",
        choices=("session", "query"),
        default="session",
        help=(
            "analyze individual sessions (default), or first average repeated "
            "sessions for the same query as a dependence-sensitivity check"
        ),
    )
    parser.add_argument(
        "--fdr-scope",
        choices=("per-source-method", "per-query-type", "all"),
        default="per-source-method",
        help=(
            "family for Benjamini-Hochberg adjustment: all metrics and query "
            "types within each input/method (default), metrics within each "
            "query type, or every reported test"
        ),
    )
    return parser.parse_args(args)


def resolve_inputs(inputs):
    """Resolve explicit files and result directories to unique CSV paths."""
    paths = []
    for input_path in inputs:
        path = Path(input_path)
        if path.is_dir():
            matches = sorted(path.glob("embedding_analysis_*.csv"))
            if not matches:
                raise FileNotFoundError(
                    f"No embedding_analysis_*.csv files found in {path}"
                )
            paths.extend(matches)
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Input does not exist: {path}")

    return list(dict.fromkeys(path.resolve() for path in paths))


def load_analysis_files(paths, metrics):
    """Load CSVs, validate their schema, and label each independent run."""
    frames = []
    required_columns = {"query_type", "query", "precision", *metrics}

    for path in paths:
        frame = pd.read_csv(path)
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )
        if frame.empty:
            raise ValueError(f"{path} contains no analysis rows")

        frame = frame.copy()
        frame.insert(0, "source_file", str(path))
        for column in ("precision", *metrics):
            numeric_values = pd.to_numeric(frame[column], errors="coerce")
            invalid_values = frame[column].notna() & numeric_values.isna()
            if invalid_values.any():
                raise ValueError(
                    f"{path} has {invalid_values.sum()} non-numeric value(s) "
                    f"in {column}"
                )
            frame[column] = numeric_values

        precision = frame["precision"].dropna()
        valid_precision = precision.between(
            -RANGE_TOLERANCE,
            1 + RANGE_TOLERANCE,
            inclusive="both",
        )
        if not valid_precision.all():
            raise ValueError(f"{path} has precision values outside [0, 1]")
        frame["precision"] = frame["precision"].clip(0, 1)

        for metric in set(metrics).intersection(PERFORMANCE_METRICS):
            metric_values = frame[metric].dropna()
            valid_metric = metric_values.between(
                -RANGE_TOLERANCE,
                1 + RANGE_TOLERANCE,
                inclusive="both",
            )
            if not valid_metric.all():
                raise ValueError(
                    f"{path} has {metric} values outside the expected [0, 1] range"
                )
            frame[metric] = frame[metric].clip(0, 1)
        frame["_session_count"] = 1
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def set_analysis_unit(data, metrics, analysis_unit):
    """Optionally average repeated sessions from the same query.

    Query-level aggregation is deliberately opt-in.  It is useful when several
    sessions from a single logical query would otherwise make the independent
    observation assumption behind the p-values less plausible.
    """
    if analysis_unit == "session":
        return data.copy()

    group_columns = ["source_file", "query_type", "query"]
    return (
        data.groupby(group_columns, as_index=False, dropna=False)
        .agg(
            **{
                column: (column, "mean")
                for column in ("precision", *metrics)
            },
            _session_count=("_session_count", "sum"),
        )
    )


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values in the original order."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.size == 0:
        return p_values

    order = np.argsort(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted_ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def correlation_result(frame, metric, method_name, min_samples):
    """Compute one complete-case correlation plus transparent diagnostics."""
    values = frame[["precision", metric, "_session_count"]].replace(
        [np.inf, -np.inf], np.nan
    )
    values = values.dropna()
    result = {
        "metric": metric,
        "correlation": method_name,
        "num_observations": len(values),
        "num_sessions": int(values["_session_count"].sum()),
        "num_queries": frame.loc[values.index, "query"].nunique(),
        "num_dropped_rows": len(frame) - len(values),
        "num_unique_precision": values["precision"].nunique(),
        "coefficient": np.nan,
        "p_value": np.nan,
        "status": "ok",
    }

    if len(values) < min_samples:
        result["status"] = "insufficient_samples"
        return result
    if values["precision"].nunique() < 2:
        result["status"] = "constant_precision"
        return result
    if values[metric].nunique() < 2:
        result["status"] = "constant_metric"
        return result

    if method_name == "spearman":
        test_result = stats.spearmanr(values["precision"], values[metric])
    else:
        test_result = stats.pearsonr(values["precision"], values[metric])
    result["coefficient"] = float(test_result.statistic)
    result["p_value"] = float(test_result.pvalue)
    return result


def _fdr_group_columns(fdr_scope):
    if fdr_scope == "per-source-method":
        return ["source_file", "correlation"]
    if fdr_scope == "per-query-type":
        return ["source_file", "query_type", "correlation"]
    return []


def apply_fdr(correlations, alpha, fdr_scope):
    """Add BH-adjusted p-values using an explicitly selected test family."""
    correlations = correlations.copy()
    correlations["p_value_fdr_bh"] = np.nan
    family_columns = _fdr_group_columns(fdr_scope)
    families = (
        [(None, correlations)]
        if not family_columns
        else correlations.groupby(family_columns, sort=False, dropna=False)
    )
    for _, family in families:
        valid_indices = family.index[family["p_value"].notna()]
        if len(valid_indices):
            correlations.loc[valid_indices, "p_value_fdr_bh"] = benjamini_hochberg(
                correlations.loc[valid_indices, "p_value"].to_numpy()
            )
    correlations["significant_fdr"] = (
        correlations["p_value_fdr_bh"].notna()
        & (correlations["p_value_fdr_bh"] <= alpha)
    )
    return correlations


def compute_correlations(data, metrics, methods, min_samples, alpha, fdr_scope):
    """Calculate overall and per-query-type associations for every input file."""
    rows = []
    for source_file, source_data in data.groupby("source_file", sort=False):
        groups = [("ALL", source_data)]
        groups.extend(source_data.groupby("query_type", sort=True, dropna=False))
        for query_type, group in groups:
            for method_name in methods:
                for metric in metrics:
                    result = correlation_result(group, metric, method_name, min_samples)
                    result["source_file"] = source_file
                    result["query_type"] = query_type
                    rows.append(result)

    correlations = apply_fdr(pd.DataFrame(rows), alpha, fdr_scope)
    column_order = [
        "source_file",
        "query_type",
        "metric",
        "correlation",
        "num_observations",
        "num_sessions",
        "num_queries",
        "num_dropped_rows",
        "num_unique_precision",
        "coefficient",
        "p_value",
        "p_value_fdr_bh",
        "significant_fdr",
        "status",
    ]
    return correlations[column_order]


def summarize_performance(data, metrics):
    """Summarize metric distributions for every query-type/precision stratum."""
    frames = []
    for source_file, source_data in data.groupby("source_file", sort=False):
        groups = [("ALL", source_data)]
        groups.extend(source_data.groupby("query_type", sort=True, dropna=False))
        for query_type, group in groups:
            grouped = group.groupby("precision", dropna=False)
            summary = grouped[list(metrics)].agg(["mean", "std", "median"])
            summary.columns = [
                f"{metric}_{statistic}" for metric, statistic in summary.columns
            ]
            summary.insert(0, "num_queries", grouped["query"].nunique())
            summary.insert(0, "num_sessions", grouped["_session_count"].sum())
            summary.insert(0, "num_observations", grouped.size())
            summary = summary.reset_index()
            summary.insert(0, "query_type", query_type)
            summary.insert(0, "source_file", source_file)
            frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def summarize_precision(data):
    """Summarize observed precision overall and separately per query type."""
    rows = []
    for source_file, source_data in data.groupby("source_file", sort=False):
        groups = [("ALL", source_data)]
        groups.extend(source_data.groupby("query_type", sort=True, dropna=False))
        for query_type, group in groups:
            values = group["precision"].replace([np.inf, -np.inf], np.nan).dropna()
            contributing = group.loc[values.index]
            rows.append(
                {
                    "source_file": source_file,
                    "query_type": query_type,
                    "num_observations": len(values),
                    "num_sessions": int(contributing["_session_count"].sum()),
                    "num_queries": contributing["query"].nunique(),
                    "min": values.min(),
                    "p10": values.quantile(0.10),
                    "q1": values.quantile(0.25),
                    "median": values.median(),
                    "q3": values.quantile(0.75),
                    "p90": values.quantile(0.90),
                    "max": values.max(),
                    "mean": values.mean(),
                    "std": values.std(),
                    "fraction_below_0.50": (values < 0.50).mean(),
                    "fraction_below_0.75": (values < 0.75).mean(),
                    "fraction_perfect": (values == 1.0).mean(),
                }
            )
    return pd.DataFrame(rows)


def print_significant_results(correlations, alpha):
    """Print FDR-significant trends without hiding non-significant CSV output."""
    significant = correlations[correlations["significant_fdr"]].copy()
    print(f"\nFDR-significant correlations (q <= {alpha:g})")
    if significant.empty:
        print("None.")
        return

    significant["absolute_coefficient"] = significant["coefficient"].abs()
    significant = significant.sort_values(
        ["source_file", "query_type", "correlation", "absolute_coefficient"],
        ascending=[True, True, True, False],
    )
    columns = [
        "source_file",
        "query_type",
        "metric",
        "correlation",
        "num_observations",
        "coefficient",
        "p_value_fdr_bh",
    ]
    print(
        significant[columns].to_string(
            index=False,
            formatters={
                "coefficient": "{:.4f}".format,
                "p_value_fdr_bh": "{:.3g}".format,
            },
        )
    )


def create_run_output_dir(output_dir):
    """Create a timestamped directory for one analysis invocation."""
    run_output_dir = output_dir / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_output_dir.mkdir(parents=True, exist_ok=False)
    return run_output_dir


def main(args=None):
    args = parse_args(args)
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if args.min_samples < 3:
        raise ValueError("min_samples must be at least 3")
    if len(set(args.metrics)) != len(args.metrics):
        raise ValueError("metrics must not contain duplicates")
    if len(set(args.correlations)) != len(args.correlations):
        raise ValueError("correlations must not contain duplicates")

    paths = resolve_inputs(args.inputs)
    loaded_data = load_analysis_files(paths, args.metrics)
    data = set_analysis_unit(loaded_data, args.metrics, args.analysis_unit)
    correlations = compute_correlations(
        data,
        args.metrics,
        args.correlations,
        args.min_samples,
        args.alpha,
        args.fdr_scope,
    )
    performance_summary = summarize_performance(data, args.metrics)
    precision_summary = summarize_precision(data)

    run_output_dir = create_run_output_dir(args.output_dir)
    correlations_path = run_output_dir / "precision_correlations.csv"
    summary_path = run_output_dir / "performance_by_precision.csv"
    precision_summary_path = run_output_dir / "precision_distribution.csv"
    metadata_path = run_output_dir / "analysis_metadata.json"
    correlations.drop(columns=list(CSV_PROVENANCE_COLUMNS)).to_csv(
        correlations_path, index=False
    )
    performance_summary.drop(columns=list(CSV_PROVENANCE_COLUMNS)).to_csv(
        summary_path, index=False
    )
    precision_summary.drop(columns=list(CSV_PROVENANCE_COLUMNS)).to_csv(
        precision_summary_path, index=False
    )
    metadata_path.write_text(
        json.dumps(
            {
                "input_files": [str(path) for path in paths],
                "metrics": args.metrics,
                "correlations": args.correlations,
                "analysis_unit": args.analysis_unit,
                "fdr_scope": args.fdr_scope,
                "alpha": args.alpha,
                "min_samples": args.min_samples,
                "num_loaded_sessions": len(loaded_data),
                "num_analysis_observations": len(data),
                "precision_summary_quantiles": list(PRECISION_QUANTILES),
                "precision_summary_thresholds": list(PRECISION_THRESHOLDS),
            },
            indent=2,
        )
        + "\n"
    )

    print(
        f"Loaded {len(loaded_data)} session rows from {len(paths)} file(s); "
        f"analyzed {len(data)} {args.analysis_unit} observation(s)."
    )
    print(f"Saved correlations to {correlations_path}")
    print(f"Saved grouped performance to {summary_path}")
    print(f"Saved precision distribution to {precision_summary_path}")
    print(f"Saved analysis metadata to {metadata_path}")
    print_significant_results(correlations, args.alpha)


if __name__ == "__main__":
    main()
