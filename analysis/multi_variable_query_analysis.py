import argparse
import os
import os.path as osp
import re
from collections import OrderedDict, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rc('font', family='Nimbus Sans')

def extract_multi_variable_queries(file_path):
    """Extract NDCG@10 values for multi-variable queries from a results file."""
    multi_var_data = {}
    
    with open(osp.join(file_path, "all_metrics_test_mixed.txt"), 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            
            _, query_type, metric, value = parts
            
            if metric != "ndcg@10:":
                continue
            
            value = float(value)
            
            match = re.match(r'(.+?)(\d+)$', query_type)
            if match:
                base_type = match.group(1)
                index = int(match.group(2))
                
                # Only include query types that have multiple indices
                # We'll filter this later to only include types with >1 index
                if base_type not in multi_var_data:
                    multi_var_data[base_type] = {}
                multi_var_data[base_type][index] = value * 100  # Convert to percentage
    
    # Filter to only include query types with multiple indices
    filtered_data = {base_type: indices for base_type, indices in multi_var_data.items() 
                    if len(indices) > 1}
    
    return filtered_data

def create_multi_variable_analysis(output_dir="plots"):
    """Create analysis and visualization for multi-variable queries in FULL MODE SCORE results."""
    
    # FULL MODE SCORE results paths
    full_mode_score_results = OrderedDict([
        ("FB15k237", "results/fb15k237-betae_10_0.0002_score_test_mixed_full_1757349830_k9k9hl3w"),
        ("Hetionet", "results/hetionet_10_0.001_score_test_mixed_full_1757349853_s6l28qfp"),
        ("NELL995", "results/nell-betae_10_0.0002_score_test_mixed_full_1757349943_q3v0uj0e")
    ])
    
    dataset_results = {}
    for dataset, file_path in full_mode_score_results.items():
        dataset_results[dataset] = extract_multi_variable_queries(file_path)
    
    all_query_types = set()
    for dataset_data in dataset_results.values():
        all_query_types.update(dataset_data.keys())
    
    all_query_types = sorted(all_query_types)
    
    print("=== MULTI-VARIABLE QUERY ANALYSIS (FULL MODE - SCORE) ===")
    print()
    
    print("Multi-variable query types found:")
    for query_type in all_query_types:
        max_indices = 0
        for dataset in dataset_results.values():
            if query_type in dataset:
                max_indices = max(max_indices, max(dataset[query_type].keys()) + 1)
        indices_str = ", ".join([f"{query_type}{i}" for i in range(max_indices)])
        print(f"  {query_type}: {indices_str}")
    print()
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    # fig.suptitle('NDCG@10 for Multi-Variable Queries (FULL MODE - SCORE)', fontsize=16, fontweight='bold')
    
    for dataset_idx, (dataset, data) in enumerate(dataset_results.items()):
        ax = axes[dataset_idx]
        
        x_labels = []
        y_values = []
        colors = []
        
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
        
        unique_query_types = sorted(set(data.keys()))
        query_colors = {}
        for i, query_type in enumerate(unique_query_types):
            query_colors[query_type] = nature_colors[i % len(nature_colors)]
        
        for query_type in sorted(data.keys()):
            indices = sorted(data[query_type].keys())
            for idx in indices:
                x_labels.append(f"{query_type}{idx}")
                y_values.append(data[query_type][idx])
                colors.append(query_colors.get(query_type, '#1f77b4'))
        
        x_pos = np.arange(len(x_labels))
        bars = ax.bar(x_pos, y_values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        
        ax.set_title(f'{dataset}')
        ax.set_xlabel('Query type and variable index', fontsize=12)
        ax.set_ylabel('NDCG@10 (%)', fontsize=12)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        for bar, value in zip(bars, y_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{value:.1f}', ha='center', va='bottom', fontsize=8)
        
        if y_values:
            ax.set_ylim(0, max(y_values) * 1.15)
    
    plt.tight_layout()
    plots_dir = output_dir
    if not osp.exists(plots_dir):
        os.makedirs(plots_dir)
    plt.savefig(osp.join(plots_dir, 'multi_variable_queries_full_mode_score.pdf'))
    print(f"Saved plot to {osp.join(plots_dir, 'multi_variable_queries_full_mode_score.pdf')}")
    
    print("\nDetailed NDCG@10 Results:")
    print("=" * 80)
    
    for dataset, data in dataset_results.items():
        print(f"\n{dataset}:")
        print("-" * 40)
        
        for query_type in sorted(data.keys()):
            indices = sorted(data[query_type].keys())
            values_str = " | ".join([f"{query_type}{idx}: {data[query_type][idx]:.2f}%" 
                                   for idx in indices])
            print(f"  {values_str}")
    
    print(f"\n\nSummary Table (NDCG@10 %):")
    print("=" * 80)
    
    all_combinations = set()
    for dataset_data in dataset_results.values():
        for query_type, indices in dataset_data.items():
            for idx in indices.keys():
                all_combinations.add(f"{query_type}{idx}")
    
    all_combinations = sorted(all_combinations)
    
    table_data = []
    for combination in all_combinations:
        row = {'Query': combination}
        for dataset in dataset_results.keys():
            match = re.match(r'(.+?)(\d+)$', combination)
            if match:
                base_type = match.group(1)
                index = int(match.group(2))
                
                if (base_type in dataset_results[dataset] and 
                    index in dataset_results[dataset][base_type]):
                    row[dataset] = f"{dataset_results[dataset][base_type][index]:.2f}"
                else:
                    row[dataset] = "-"
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    print(df.to_string(index=False))
    
    return dataset_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot preference alignment at query variables.")
    parser.add_argument("--output-dir", default="plots")
    results = create_multi_variable_analysis(parser.parse_args().output_dir)
