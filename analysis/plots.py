import argparse
import json
from pathlib import Path

import itertools
import os
import os.path as osp
import pickle as p
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


plt.rc('font', family='Nimbus Sans')


def print_markdown_table(title: str, time_steps: np.ndarray, rows: list[tuple[str, np.ndarray]]) -> None:
    """Print the values represented by a plot as a Markdown table."""
    headers = ["Method / t", *(f"{time_step}" for time_step in time_steps)]
    print(f"\n### {title}\n")
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---", *(["---:"] * len(time_steps))]) + " |")

    for method_name, values in rows:
        escaped_method_name = method_name.replace("|", r"\|")
        formatted_values = (f"{value:.1f}" for value in values)
        print("| " + " | ".join([escaped_method_name, *formatted_values]) + " |")


def latex_table(recipe_id: str, caption: str, panels: list[tuple[str, np.ndarray, list[tuple[str, np.ndarray]]]],
                steps=(1, 5, 10)) -> str:
    """Format the panels of one recipe as a LaTeX table* with the best value per column in bold."""
    short = {"Pairwise Accuracy": "PA"}
    columns = [[row[1][list(time_steps).index(t)] for row in rows] for _, time_steps, rows in panels for t in steps]
    heads = " & ".join(rf"\multicolumn{{{len(steps)}}}{{c}}{{{short.get(title, title)}}}" for title, _, _ in panels)
    rules = "".join(rf"\cmidrule(lr){{{2 + i * len(steps)}-{1 + (i + 1) * len(steps)}}}" for i in range(len(panels)))
    lines = [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:numeric_{recipe_id}}}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule",
             rf"Method & {heads} \\", rules,
             "& " + " & ".join(f"$t={t}$" for _ in panels for t in steps) + r" \\", r"\midrule"]
    for i, (name, _) in enumerate(panels[0][2]):
        cells = [rf"\textbf{{{values[i]:.1f}}}" if f"{values[i]:.1f}" == f"{max(values):.1f}" else f"{values[i]:.1f}"
                 for values in columns]
        lines.append(" & ".join([name, *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}"]) + "\n"


def plot_metrics_comparison(
    method_to_paths: OrderedDict,
    output_filename: str,
    fig_title: str,
    add_legend: bool = False,
    heatmap: bool = False,
    output_dir: str = "plots-rebuttal",
    panels: list | None = None,
) -> None:
    """
    Plots metrics over time for multiple methods with 95% confidence intervals.
    :param method_to_paths: OrderedDict mapping method names to their result paths.
    :param output_filename: Name of the output file to save the plot.
    :param fig_title: Title for the entire figure.
    :param add_legend: Whether to add a legend to the plot.
    :param heatmap: Whether to assign colors from the Reds colormap in method order.
    """
    nature_colors = [
        '#2E3440',
        '#85AA69',
        '#5E81AC',
        '#BF616A',
        '#B48EAD',
        '#88C0D0',
        '#D08770',
        '#EBCB8B',
    ]
    
    method_color_map = {
        'SCORE': '#BF616A',
        'QTO': '#2E3440',
        'MeanCosine': '#85AA69',
        'NQR': '#5E81AC',
    }
    
    num_methods = len(method_to_paths)
    if heatmap:
        colors = plt.get_cmap('inferno')(np.linspace(0.3, 0.85, num_methods))
    else:
        colors = []
        available_colors = nature_colors.copy()
        for method_name in method_to_paths.keys():
            if method_name in method_color_map:
                color = method_color_map[method_name]
                colors.append(color)
                if color in available_colors:
                    available_colors.remove(color)
            else:
                color = available_colors.pop(0) if available_colors else nature_colors[len(colors) % len(nature_colors)]
                colors.append(color)

    metrics_all_methods = []
    method_names = method_to_paths.keys()

    for method, file_path in method_to_paths.items():
        with open(osp.join(file_path, "metrics_over_time_test_mixed.pkl"), "rb") as f:
            total_metrics_over_t_10 = p.load(f)

        mrr_hard = np.array(total_metrics_over_t_10['mrr_hard'])
        hits_at_1 = np.array(total_metrics_over_t_10['hits@1_hard'])
        hits_at_3 = np.array(total_metrics_over_t_10['hits@3_hard'])
        hits_at_10 = np.array(total_metrics_over_t_10['hits@10_hard'])
        pairwise_acc = np.array(total_metrics_over_t_10['pairwise_accuracy'])
        ndcg_at_10 = np.array(total_metrics_over_t_10['ndcg@10'])
        # ndcg_at_100 = np.array(total_metrics_over_t_10['ndcg@100'])

        metrics_all_methods.append([pairwise_acc, mrr_hard, hits_at_1, hits_at_10, ndcg_at_10])
        # metrics_all_methods.append([mrr_hard, hits_at_1, hits_at_3, hits_at_10])

    titles = ['Pairwise Accuracy', 'MRR', 'H@1', 'H@10', 'NDCG@10']
    x_start = [1, 1, 1, 1, 1]
    fig, axes = plt.subplots(1, len(titles), figsize=(10, 2.85 if add_legend else 2.5))  # Increase figure size for better spacing

    print(f"\n## {fig_title}")

    for ax, title, metric_idx in zip(axes, titles, range(len(titles))):
        num_timesteps = max([metrics_all_methods[i][metric_idx].shape[1] for i in range(num_methods)])

        if title != "Pairwise Accuracy":
            num_timesteps -= 1
        time_steps = np.arange(x_start[metric_idx], num_timesteps + x_start[metric_idx], 1)
        
        all_values = []
        table_rows = []
        
        for method_idx, (metrics, method_name, color) in enumerate(zip(metrics_all_methods, method_names, itertools.cycle(colors))):
            metric = metrics[metric_idx]
            if method_name.startswith("Base CQA model"):
                mean_val = metric[:, 0].mean() * 100
                sem = stats.sem(metric[:, 0]) * 100  # Standard error of the mean
                ci = sem * stats.t.ppf((1 + 0.95) / 2., len(metric[:, 0]) - 1)  # 95% CI
                ax.axhline(mean_val, color=color, linestyle='--')
                ax.axhspan(mean_val - ci, mean_val + ci, color=color, alpha=0.2)
                all_values.extend([mean_val - ci, mean_val + ci])
                table_rows.append((method_name, np.full(len(time_steps), mean_val)))
            else:
                if title == "Pairwise Accuracy":
                    mean_vals = metric.mean(axis=0) * 100
                    sem_vals = stats.sem(metric, axis=0) * 100
                    ci_vals = sem_vals * stats.t.ppf((1 + 0.95) / 2., len(metric) - 1)
                    ax.plot(time_steps, mean_vals, marker='.', markersize=10, color=color)
                    ax.fill_between(time_steps, mean_vals - ci_vals, mean_vals + ci_vals, 
                                  color=color, alpha=0.2)
                    all_values.extend((mean_vals - ci_vals).tolist())
                    all_values.extend((mean_vals + ci_vals).tolist())
                else:
                    mean_vals = metric.mean(axis=0)[1:] * 100
                    sem_vals = stats.sem(metric, axis=0)[1:] * 100
                    ci_vals = sem_vals * stats.t.ppf((1 + 0.95) / 2., len(metric) - 1)
                    ax.plot(time_steps, mean_vals, marker='.', markersize=10, color=color)
                    ax.fill_between(time_steps, mean_vals - ci_vals, mean_vals + ci_vals, 
                                  color=color, alpha=0.2)
                    all_values.extend((mean_vals - ci_vals).tolist())
                    all_values.extend((mean_vals + ci_vals).tolist())
                table_rows.append((method_name, mean_vals))

        print_markdown_table(title, time_steps, table_rows)
        if panels is not None:
            panels.append((title, time_steps, table_rows))

        if all_values:
            min_val = min(all_values)
            max_val = max(all_values)
            y_range = max_val - min_val
            y_min = min_val - 0.05 * abs(min_val)
            y_max = max_val + 0.05 * abs(max_val)
            ax.set_ylim(y_min, y_max)

        ax.set_ylabel(f"{title} (%)")
        ax.set_xlabel('t')
        ax.set_xticks(time_steps)
        
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # fig.suptitle(fig_title, fontsize=14, fontweight='bold', y=0.98)
    fig.suptitle(fig_title, y=0.93)
    if add_legend:
        legend_patches = [
            plt.Line2D([0], [0], color=colors[0], lw=2, linestyle='--'),
            *[plt.Line2D([0], [0], color=color, lw=3 ) for color in colors[1:num_methods]]
        ]

        fig.legend(legend_patches, method_names , loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=len(method_names))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
    else:
        fig.tight_layout(rect=(0, 0, 1, 1))
    
    plots_dir = output_dir
    if not osp.exists(plots_dir):
        os.makedirs(plots_dir)
    plt.savefig(osp.join(plots_dir, output_filename))
    plt.close(fig)
    print(f"Saved plot to {osp.join(plots_dir, output_filename)}")


def main(args=None):
    manifest = json.loads(Path(__file__).with_name("artifacts.json").read_text())
    recipes = {recipe["id"]: recipe for recipe in manifest["plots"]}
    parser = argparse.ArgumentParser(description="Reproduce comparison and robustness plots from saved metrics.")
    parser.add_argument("--plots", nargs="+", choices=[*recipes, "all"],
                        default=["fb15k237_target_comparison", "hetionet_target_comparison", "nell995_target_comparison"])
    parser.add_argument("--list", action="store_true", help="list plot recipes without loading results")
    parser.add_argument("--check-inputs", action="store_true", help="check input paths without loading pickles")
    parser.add_argument("--output-dir", default="plots-rebuttal")
    parser.add_argument("--latex-tables", type=Path, help="write one LaTeX table* per selected recipe to this .tex file")
    args = parser.parse_args(args)
    if args.list:
        for name in recipes:
            print(name)
        return
    selected = list(recipes) if "all" in args.plots else list(dict.fromkeys(args.plots))
    for name in selected:
        for _, path in recipes[name]["series"]:
            source = Path(path) / "metrics_over_time_test_mixed.pkl"
            if not source.is_file():
                parser.error(f"Missing input: {source}. Restore the Zenodo analysis artifacts first.")
    if args.check_inputs:
        print(f"All inputs present for {len(selected)} plots.")
        return
    tables = []
    datasets = {"FB15K-237": "FB15k-237", "NELL-995": "NELL-995", "Hetionet": "Hetionet"}
    scopes = {"target": "target-variable", "full": "all-variable"}
    for name in selected:
        recipe = dict(recipes[name])
        recipe.pop("id")
        series = recipe.pop("series")
        panels = [] if args.latex_tables else None
        plot_metrics_comparison(OrderedDict(series), output_dir=args.output_dir, panels=panels, **recipe)
        if panels:
            scope = scopes["full" if "_full_" in name else "target"]
            caption = (f"Numeric results for {scope} SimCQA on {datasets.get(recipe['fig_title'], recipe['fig_title'])} "
                       r"at preference-set sizes $t\in\{1,5,10\}$.")
            tables.append(latex_table(name, caption, panels))
    if tables:
        args.latex_tables.parent.mkdir(parents=True, exist_ok=True)
        args.latex_tables.write_text("\n".join(tables))
        print(f"Saved LaTeX tables to {args.latex_tables}")


if __name__ == "__main__":
    main()
