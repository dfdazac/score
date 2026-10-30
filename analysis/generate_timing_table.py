"""
Generate LaTeX table comparing Unconstrained vs SCORE timing performance.
"""

import argparse
from pathlib import Path
import os.path as osp
import re
from collections import OrderedDict

import numpy as np


fb15k237_paths = {
    "Unconstrained": "results/timings/fb15k237-betae_10_0.0002_default_test_mixed_target_1758717617_ny96wv5v",
    "SCORE": "results/timings/fb15k237-betae_10_0.0002_score_test_mixed_target_1758717780_9mz2mm8t"
}

hetionet_paths = {
    "Unconstrained": "results/timings/hetionet_10_0.0002_default_test_mixed_target_1758717974_hh6hp79t",
    "SCORE": "results/timings/hetionet_10_0.0002_score_test_mixed_target_1758718361_mbxn6pg1"
}

nell995_paths = {
    "Unconstrained": "results/timings/nell-betae_10_0.0002_default_test_mixed_target_1758729698_9q8rd33g",
    "SCORE": "results/timings/nell-betae_10_0.0002_score_test_mixed_target_1758730318_cwlj9j7s"
}


def read_timing_file(file_path):
    """
    Read and parse a timing file to extract individual execution times.
    
    Args:
        file_path: Path to the timing file
        
    Returns:
        List of execution times in seconds
    """
    times = []
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                match = re.match(r'^\d+:\s*([0-9]+\.?[0-9]*)', line)
                if match:
                    times.append(float(match.group(1)))
    except FileNotFoundError:
        print(f"Warning: Timing file not found: {file_path}")
    except Exception as e:
        print(f"Warning: Error reading {file_path}: {e}")
    
    return times


def get_method_filename(method_name):
    """Convert method name to filename format."""
    method_mapping = {
        'Unconstrained': 'default',
        'SCORE': 'score'
    }
    return method_mapping.get(method_name, method_name.lower())


def extract_timing_stats(dataset_paths, dataset_name):
    """
    Extract timing statistics for a dataset.
    
    Args:
        dataset_paths: Dictionary mapping method names to result paths
        dataset_name: Name of the dataset for reporting
        
    Returns:
        Dictionary with timing statistics for each method
    """
    stats = {}
    
    for method_name, result_path in dataset_paths.items():
        method_filename = get_method_filename(method_name)
        timing_file = osp.join(result_path, f"execution_times_test_mixed_{method_filename}.txt")
        
        times = read_timing_file(timing_file)
        
        if times:
            times_ms = [t * 1000 for t in times]
            stats[method_name] = {
                'mean_ms': np.mean(times_ms),
                'std_ms': np.std(times_ms),
                'count': len(times_ms)
            }
            print(f"{dataset_name} {method_name}: {len(times)} measurements, mean = {stats[method_name]['mean_ms']:.2f} ms")
        else:
            print(f"Warning: No timing data found for {dataset_name} {method_name}")
            stats[method_name] = None
    
    return stats


def generate_latex_table(output_file="timing_comparison_table.tex"):
    """
    Generate LaTeX table comparing Unconstrained vs SCORE performance.
    """
    print("Extracting timing statistics...")
    
    fb15k237_stats = extract_timing_stats(fb15k237_paths, "FB15k237")
    hetionet_stats = extract_timing_stats(hetionet_paths, "Hetionet")
    nell995_stats = extract_timing_stats(nell995_paths, "NELL-995")
    
    latex_table = []
    latex_table.append("\\begin{table}[htbp]")
    latex_table.append("\\centering")
    latex_table.append("\\caption{Runtime Comparison: Unconstrained vs SCORE}")
    latex_table.append("\\label{tab:runtime_comparison}")
    latex_table.append("\\begin{tabular}{lccc}")
    latex_table.append("\\toprule")
    latex_table.append("Dataset & Unconstrained (ms) & SCORE (ms) & $\\Delta$ (ms) \\\\")
    latex_table.append("\\midrule")
    
    datasets = [
        ("FB15k237", fb15k237_stats),
        ("Hetionet", hetionet_stats),
        ("NELL-995", nell995_stats)
    ]
    
    for dataset_name, stats in datasets:
        if stats["Unconstrained"] is not None and stats["SCORE"] is not None:
            unconstrained_mean = stats["Unconstrained"]["mean_ms"]
            score_mean = stats["SCORE"]["mean_ms"]
            delta = score_mean - unconstrained_mean
            
            unconstrained_str = f"{unconstrained_mean:.2f}"
            score_str = f"{score_mean:.2f}"
            
            if delta >= 0:
                delta_str = f"+{delta:.2f}"
            else:
                delta_str = f"{delta:.2f}"
            
            latex_table.append(f"{dataset_name} & {unconstrained_str} & {score_str} & {delta_str} \\\\")
            
            print(f"\n{dataset_name} Summary:")
            print(f"  Unconstrained: {unconstrained_mean:.2f} ± {stats['Unconstrained']['std_ms']:.2f} ms")
            print(f"  SCORE: {score_mean:.2f} ± {stats['SCORE']['std_ms']:.2f} ms")
            print(f"  Delta: {delta_str} ms ({delta/unconstrained_mean*100:+.1f}%)")
        else:
            latex_table.append(f"{dataset_name} & N/A & N/A & N/A \\\\")
            print(f"Warning: Missing data for {dataset_name}")
    
    latex_table.append("\\bottomrule")
    latex_table.append("\\end{tabular}")
    latex_table.append("\\end{table}")
    
    table_str = "\n".join(latex_table)
    
    print("\n" + "="*60)
    print("LATEX TABLE:")
    print("="*60)
    print(table_str)
    print("="*60)
    
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        f.write(table_str)
    
    print(f"\nLaTeX table saved to: {output_file}")
    
    return table_str


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the execution-time comparison table.")
    parser.add_argument("--output-file", default="timing_comparison_table.tex")
    generate_latex_table(parser.parse_args().output_file)

