import argparse
import os
import os.path as osp
import pickle as p
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


plt.rc('font', family='Nimbus Sans')


METRICS = OrderedDict([
    ("Pairwise Accuracy", ("pairwise_accuracy", False)),
    ("MRR", ("mrr_hard", True)),
    ("H@1", ("hits@1_hard", True)),
    ("H@10", ("hits@10_hard", True)),
    ("NDCG@10", ("ndcg@10", True)),
])

BASE_MODEL_COLORS = {
    "SCORE + QTO": "#2E3440",
    "SCORE + GNN-QE": "#5E81AC",
    "SCORE + UltraQuery": "#BF616A",
}

RESULT_PAIRS = OrderedDict([
    (("FB15K-237", "target"), OrderedDict([
        ("SCORE + QTO", (
            "results/fb15k237-betae_10_0.0002_default_test_mixed_target_1757178216_rq8chcd6",
            "results/fb15k237-betae_10_0.0002_score_test_mixed_target_1757349746_vcvn45r2",
        )),
        ("SCORE + GNN-QE", (
            "results/fb15k237-betae_gnnqe_default_test_mixed_target_1775320179",
            "results/fb15k237-betae_gnnqe_score_1.0_0.5_complex_test_mixed_target_1775363573",
        )),
        ("SCORE + UltraQuery", (
            "results/fb15k237-betae_ultraquery_default_test_mixed_target_1775503434",
            "results/fb15k237-betae_ultraquery_score_1.0_0.5_complex_test_mixed_target_1775503452",
        )),
    ])),
    (("FB15K-237", "full"), OrderedDict([
        ("SCORE + QTO", (
            "results/fb15k237-betae_10_0.0002_default_test_mixed_full_1757178217_q1f9v156",
            "results/fb15k237-betae_10_0.0002_score_test_mixed_full_1757349830_k9k9hl3w",
        )),
        ("SCORE + GNN-QE", (
            "results/fb15k237-betae_gnnqe_default_test_mixed_full_1775400362",
            "results/fb15k237-betae_gnnqe_score_1.0_0.5_complex_test_mixed_full_1775400213",
        )),
        ("SCORE + UltraQuery", (
            "results/fb15k237-betae_ultraquery_default_test_mixed_full_1775503450",
            "results/fb15k237-betae_ultraquery_score_1.0_0.5_complex_test_mixed_full_1775503442",
        )),
    ])),
    (("NELL995", "target"), OrderedDict([
        ("SCORE + QTO", (
            "results/nell-betae_10_0.0002_default_test_mixed_target_1757178211_0pf4oo3l",
            "results/nell-betae_10_0.0002_score_test_mixed_target_1757349914_mim7r1ox",
        )),
        ("SCORE + GNN-QE", (
            "results/nell-betae_gnnqe_default_test_mixed_target_1775400701",
            "results/nell-betae_gnnqe_score_1.0_0.25_complex_test_mixed_target_1775400759",
        )),
        ("SCORE + UltraQuery", (
            "results/nell-betae_ultraquery_default_test_mixed_target_1775503445",
            "results/nell-betae_ultraquery_score_1.0_0.25_complex_test_mixed_target_1775503440",
        )),
    ])),
    (("NELL995", "full"), OrderedDict([
        ("SCORE + QTO", (
            "results/nell-betae_10_0.0002_default_test_mixed_full_1757178218_9jqnj61o",
            "results/nell-betae_10_0.0002_score_test_mixed_full_1757349943_q3v0uj0e",
        )),
        ("SCORE + GNN-QE", (
            "results/nell-betae_gnnqe_default_test_mixed_full_1775400662",
            "results/nell-betae_gnnqe_score_1.0_0.25_complex_test_mixed_full_1775400819",
        )),
        ("SCORE + UltraQuery", (
            "results/nell-betae_ultraquery_default_test_mixed_full_1775503441",
            "results/nell-betae_ultraquery_score_1.0_0.25_complex_test_mixed_full_1775503452",
        )),
    ])),
])


def load_metrics(result_path: str) -> dict:
    metrics_path = osp.join(result_path, "metrics_over_time_test_mixed.pkl")
    with open(metrics_path, "rb") as f:
        return p.load(f)


def metric_delta_over_time(base_metrics: dict, score_metrics: dict, metric_key: str, skip_score_baseline: bool) -> np.ndarray:
    base_values = np.array(base_metrics[metric_key])
    score_values = np.array(score_metrics[metric_key])

    if len(base_values) != len(score_values):
        raise ValueError(
            f"Cannot compute paired delta for {metric_key}: "
            f"base has {len(base_values)} rows, SCORE has {len(score_values)} rows"
        )

    base_baseline = base_values[:, 0][:, None]
    score_over_time = score_values[:, 1:] if skip_score_baseline else score_values

    return (score_over_time - base_baseline) * 100


def confidence_interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean_values = values.mean(axis=0)
    sem_values = stats.sem(values, axis=0)
    ci_values = sem_values * stats.t.ppf((1 + 0.95) / 2., len(values) - 1)
    return mean_values, ci_values


def plot_base_model_delta(
    dataset_name: str,
    mode: str,
    model_to_paths: OrderedDict,
    output_filename: str,
    add_legend: bool = True,
    output_dir: str = "plots-base-model-study",
) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 2.85 if add_legend else 2.5))
    all_metric_deltas = OrderedDict()

    for model_name, (base_path, score_path) in model_to_paths.items():
        base_metrics = load_metrics(base_path)
        score_metrics = load_metrics(score_path)
        model_deltas = OrderedDict()

        for title, (metric_key, skip_score_baseline) in METRICS.items():
            model_deltas[title] = metric_delta_over_time(
                base_metrics,
                score_metrics,
                metric_key,
                skip_score_baseline,
            )

        all_metric_deltas[model_name] = model_deltas

    for ax, (title, _) in zip(axes, METRICS.items()):
        all_values = []
        max_time_steps = 0

        for model_name, metric_deltas in all_metric_deltas.items():
            delta = metric_deltas[title]
            max_time_steps = max(max_time_steps, delta.shape[1])
            time_steps = np.arange(1, delta.shape[1] + 1)
            mean_values, ci_values = confidence_interval(delta)
            color = BASE_MODEL_COLORS[model_name]

            ax.plot(time_steps, mean_values, marker='.', markersize=10, color=color)
            ax.fill_between(
                time_steps,
                mean_values - ci_values,
                mean_values + ci_values,
                color=color,
                alpha=0.2,
            )

            all_values.extend((mean_values - ci_values).tolist())
            all_values.extend((mean_values + ci_values).tolist())
            print(f"{dataset_name} {mode} {model_name} - Final delta of {title}: {mean_values[-1]:.1f} pp")

        ax.axhline(0, color="#A0A0A0", linestyle="--", linewidth=1)

        if all_values:
            min_val = min(all_values + [0])
            max_val = max(all_values + [0])
            padding = max((max_val - min_val) * 0.05, 0.1)
            ax.set_ylim(min_val - padding, max_val + padding)

        ax.set_ylabel(f"{title} delta (pp)")
        ax.set_xlabel('t')
        ax.set_xticks(np.arange(1, max_time_steps + 1))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f'{x:.1f}'))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle(f"{dataset_name} - {mode.title()} Mode: SCORE Delta vs. Base Model", y=0.93)

    if add_legend:
        legend_patches = [
            plt.Line2D([0], [0], color=BASE_MODEL_COLORS[model_name], lw=3)
            for model_name in model_to_paths.keys()
        ]
        fig.legend(
            legend_patches,
            model_to_paths.keys(),
            loc='lower center',
            bbox_to_anchor=(0.5, -0.01),
            ncol=len(model_to_paths),
        )
        fig.tight_layout(rect=(0, 0.1, 1, 1))
    else:
        fig.tight_layout(rect=(0, 0, 1, 1))

    plots_dir = output_dir
    if not osp.exists(plots_dir):
        os.makedirs(plots_dir)

    output_path = osp.join(plots_dir, output_filename)
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


def output_filename(dataset_name: str, mode: str) -> str:
    dataset_slug = dataset_name.lower().replace("-", "").replace("_", "")
    return f"{dataset_slug}_{mode}_base_model_delta.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SCORE improvements across query backbones.")
    parser.add_argument("--dataset", choices=["FB15K-237", "NELL995"])
    parser.add_argument("--mode", choices=["target", "full"])
    parser.add_argument("--output-dir", default="plots-base-model-study")
    args = parser.parse_args()
    for (dataset_name, mode), model_to_paths in RESULT_PAIRS.items():
        if args.dataset and args.dataset != dataset_name:
            continue
        if args.mode and args.mode != mode:
            continue
        plot_base_model_delta(
            dataset_name,
            mode,
            model_to_paths,
            output_filename(dataset_name, mode),
            add_legend=True,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
