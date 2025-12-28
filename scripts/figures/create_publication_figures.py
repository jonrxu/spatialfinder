import argparse
import os
import json
import logging
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import re
import zarr
import numpy as np
import h5py
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

# --- Setup Global Styles ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

mpl.rcParams.update({
    'font.size': 18, 'axes.titlesize': 22, 'axes.labelsize': 20,
    'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18
})

MODEL_COLORS = {
    'SpatialFinder (ours)': 'red', 'CONCH': 'cornflowerblue',
    'PLIP': 'forestgreen', 'MUSK': 'purple'
}
FULL_DURATIONS = {'lung': 19, 'colon': 49, 'kidney': 20, 'prostate': 21}
WINDOW_SIZE = 8

# --- Data Loading Helpers ---

def find_unified_model_data(benchmark_type, eval_dir, specified_weight=None):
    if benchmark_type == 'diversity':
        sweep_eval_path = os.path.join(eval_dir, 'diversity_sweep')
        run_name_prefix = 'diversity-visual-weight'
    else: # tumor
        sweep_eval_path = os.path.join(eval_dir, 'text_weight_sweep')
        run_name_prefix = 'text-weight'
    
    if not os.path.exists(sweep_eval_path):
        logger.warning(f"Evaluation directory not found for {benchmark_type}: {sweep_eval_path}")
        return None, None

    if specified_weight is not None:
        logger.info(f"Using specified weight for {benchmark_type}: {specified_weight}")
        weight_str = f"{specified_weight:.1f}"
        eval_filename = f"eval_{run_name_prefix}-{weight_str}.json"
        file_path = os.path.join(sweep_eval_path, eval_filename)
        if not os.path.exists(file_path):
            logger.error(f"Specified evaluation file not found: {file_path}")
            return None, None
        with open(file_path, 'r') as f:
            return json.load(f), weight_str
    else:
        logger.info(f"Finding best performing model for {benchmark_type} based on Average Top-K IoU...")
        best_avg_iou = -1.0
        best_data = None
        best_weight = None
        desired_k_values = {10, 50, 100, 500, 1000}

        for filename in os.listdir(sweep_eval_path):
            if not (filename.startswith('eval_') and filename.endswith('.json')):
                continue
            
            file_path = os.path.join(sweep_eval_path, filename)
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            iou_data = data.get('set_iou_top_k', {})
            if not iou_data:
                continue

            iou_scores = [iou_data[str(k)] for k in desired_k_values if str(k) in iou_data]
            
            if not iou_scores:
                continue
                
            avg_iou = sum(iou_scores) / len(iou_scores)

            if avg_iou > best_avg_iou:
                best_avg_iou = avg_iou
                best_data = data
                best_weight = filename.rsplit('-', 1)[-1].replace('.json', '')
        
        if not best_data:
            logger.warning(f"Could not determine best model for {benchmark_type} using Average Top-K IoU.")
            return None, None
            
        logger.info(f"Best model for {benchmark_type} found with weight {best_weight} (Avg IoU: {best_avg_iou:.4f})")
        return best_data, best_weight

def load_baseline_data(baseline_dir, model_name, benchmark_type):
    eval_path = os.path.join(baseline_dir, model_name, f'{benchmark_type}_evaluation.json')
    if not os.path.exists(eval_path):
        logger.warning(f"Baseline evaluation file not found, skipping: {eval_path}")
        return None
    try:
        with open(eval_path, 'r') as f: return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Error reading baseline evaluation file {eval_path}: {e}")
        return None

def parse_summary_file(file_path):
    if not os.path.exists(file_path):
        logger.error(f"Summary report not found: {file_path}")
        return None
    with open(file_path, 'r') as f: content = f.read()
    
    benchmarks = {}
    sections = re.split(r'(?m)^## ', content)
    for section in sections:
        if not section.strip(): continue
        lines = section.strip().split('\n')
        benchmark_name = lines[0].strip().replace(" Benchmark", "")
        if benchmark_name not in ["Diversity", "Tumor"]: continue
        
        data = []
        for line in lines[3:]:
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if len(parts) != 6: continue
            model_name, rho_str, _, _, _, _ = parts
            try:
                data.append({'model': model_name, 'rho': float(rho_str)})
            except (ValueError, IndexError):
                continue
        if data:
            benchmarks[benchmark_name] = data
    return benchmarks

def parse_k_curve_data(sweep_eval_path):
    results, all_k_values = [], set()
    if not os.path.exists(sweep_eval_path):
        logger.warning(f"Sweep evaluation directory not found: {sweep_eval_path}.")
        return results, sorted(list(all_k_values))

    for filename in sorted(os.listdir(sweep_eval_path)):
        if filename.startswith('eval_') and filename.endswith('.json'):
            file_path = os.path.join(sweep_eval_path, filename)
            try:
                with open(file_path, 'r') as f: data = json.load(f)
                if 'error' in data: continue
                weight = float(filename.rsplit('-', 1)[-1].replace('.json', ''))
                iou_data = data.get('set_iou_top_k', {})
                for k in iou_data.keys(): all_k_values.add(int(k))
                results.append({'weight': weight, **iou_data})
            except (IOError, json.JSONDecodeError, ValueError) as e:
                logger.warning(f"Could not parse {filename}: {e}")
                continue
    
    results.sort(key=lambda x: x['weight'])
    return results, sorted(list(all_k_values))

def parse_ablation_data(file_path, tissue_name):
    if not os.path.exists(file_path):
        logger.error(f"Ablation summary report not found: {file_path}")
        return None
    with open(file_path, 'r') as f: content = f.read()
    
    benchmarks = {}
    sections = re.split(r'(?m)^## ', content)
    for section in sections:
        if not section.strip(): continue
        lines = section.strip().split('\n')
        benchmark_name = lines[0].strip().replace(" Benchmark", "")
        if benchmark_name not in ["Diversity", "Tumor"]: continue
        
        header_parts = [p.strip() for p in lines[1].split('|') if p.strip()]
        k_values = [re.search(r'\d+', h).group(0) for h in header_parts if 'Overlap' in h]
        
        data = []
        for line in lines[3:]:
            parts = [p.strip() for p in line.split('|') if p.strip()]
            if len(parts) < 3: continue
            
            time_slice_label = parts[0]
            if "min" in time_slice_label: time_val = int(re.search(r'(\d+)', time_slice_label).group(1))
            elif "Full" in time_slice_label: time_val = FULL_DURATIONS.get(tissue_name.lower(), 0)
            else: continue
            
            try:
                row_data = {'time': time_val, 'rho': float(parts[1])}
                for i, k in enumerate(k_values):
                    row_data[f'overlap_{k}'] = float(parts[2 + i].replace('%', ''))
                data.append(row_data)
            except (ValueError, IndexError): continue
        if data:
            benchmarks[benchmark_name] = {'data': sorted(data, key=lambda x: x['time']), 'k_values': k_values}
    return benchmarks

def parse_ranking_file(file_path):
    """Parses a ranking.txt file to extract coordinates and scores."""
    if not os.path.exists(file_path):
        logger.warning(f"Ranking file not found: {file_path}"); return []
    
    scores = []
    # This regex now correctly handles both 'Coord: (R, C)' and 'Top-Left: (R, C)' formats
    coord_pattern = re.compile(r'\((\d+), (\d+)\)')
    score_pattern = re.compile(r'Score: ([\d\.\-]+)')
    
    with open(file_path, 'r') as f:
        for line in f:
            coord_match = coord_pattern.search(line)
            score_match = score_pattern.search(line)
            if coord_match and score_match:
                r, c = int(coord_match.group(1)), int(coord_match.group(2))
                score = float(score_match.group(1))
                scores.append(((r, c), score))
    return scores
# --- Plotting Functions ---

def plot_single_summary(ax, data, title):
    sweep_results, baselines = [], {}
    for item in data:
        try:
            item['weight'] = float(item['model']); sweep_results.append(item)
        except ValueError:
            baselines[item['model']] = item
    
    sweep_results.sort(key=lambda x: x['weight'])
    musk_data = next((res for res in sweep_results if res['weight'] == 1.0), None)
    if musk_data: baselines['MUSK'] = musk_data
    
    if sweep_results:
        x_coords, y_coords = [res['weight'] for res in sweep_results], [res['rho'] for res in sweep_results]
        ax.plot(x_coords, y_coords, marker='o', linestyle='-', color=MODEL_COLORS['SpatialFinder (ours)'], zorder=5)

    for name, baseline_data in sorted(baselines.items()):
        if name in MODEL_COLORS and 'rho' in baseline_data:
            ax.axhline(y=baseline_data['rho'], color=MODEL_COLORS[name], linestyle='--', linewidth=2.5, zorder=4)

    ax.set_title(title, fontweight='bold'); ax.set_xticks([0.0, 0.5, 1.0]); ax.grid(True, which='both', linestyle=':', linewidth=0.8)

def plot_single_k_curve(ax, results, available_k, title):
    ax.set_title(title, fontweight='bold')
    if not results:
        logger.warning(f"No K-curve data for {title}, skipping."); ax.axis('off'); return

    desired_k_values = [10, 50, 100, 500, 1000]
    palette = sns.color_palette("viridis", n_colors=len(desired_k_values))
    k_value_colors = {k: color for k, color in zip(desired_k_values, palette)}

    k_to_plot = [k for k in desired_k_values if k in available_k]
    for k in k_to_plot:
        k_str = str(k)
        x_coords = [res['weight'] for res in results if k_str in res]
        y_coords = [res[k_str] for res in results if k_str in res]
        if x_coords and y_coords:
            ax.plot(x_coords, y_coords, marker='o', linestyle='-', color=k_value_colors.get(k), label=f'IoU @ {k}')
    
    ax.set_xticks([0.0, 0.5, 1.0]); ax.grid(True, which='both', linestyle=':', linewidth=0.8)
    
def plot_single_topk_comparison(ax, models_to_plot, title):
    ax.set_title(title, fontweight='bold')
    desired_k_values = {10, 50, 100, 500, 1000}
    for model_name, model_data in models_to_plot.items():
        if not model_data: continue
        metric_data = model_data.get('top_k_overlap', {})
        if not metric_data: continue
        available_k = {int(k) for k in metric_data.keys()}
        k_to_plot = sorted(list(available_k.intersection(desired_k_values)))
        if not k_to_plot: continue
        scores = [metric_data[str(k)] for k in k_to_plot]
        k_labels = [str(k) for k in k_to_plot]
        ax.plot(k_labels, scores, marker='o', linestyle='-', color=MODEL_COLORS[model_name], label=model_name)
    ax.grid(True, which='both', linestyle=':', linewidth=0.8)

def plot_single_ablation(ax, data, available_k, title, tissue_name):
    ax.set_title(title, fontweight='bold')
    if not data:
        logger.warning(f"No ablation data for {title}, skipping."); ax.axis('off'); return

    desired_k_values = [100, 500, 1000]
    palette = sns.color_palette("viridis", n_colors=len(desired_k_values))
    k_value_colors = {k: color for k, color in zip(desired_k_values, palette)}

    k_to_plot = [k for k in desired_k_values if str(k) in available_k]
    for k in k_to_plot:
        x_coords = [d['time'] for d in data['data']]
        y_coords = [d[f'overlap_{k}'] / 100.0 for d in data['data']]
        ax.plot(x_coords, y_coords, marker='o', linestyle='-', color=k_value_colors.get(k), label=f'Overlap @ {k}')

    ax.set_xticks([d['time'] for d in data['data']])
    ax.set_xticklabels([str(d['time']) for d in data['data']])
    ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter()) # Prevent scientific notation or weird scaling
    ax.grid(True, which='both', linestyle=':', linewidth=0.8)

def plot_single_ablation_rho(ax, data, title):
    ax.set_title(title, fontweight='bold')
    if not data:
        logger.warning(f"No ablation data for {title}, skipping."); ax.axis('off'); return
        
    x_coords = [d['time'] for d in data['data']]
    y_coords = [d['rho'] for d in data['data']]
    ax.plot(x_coords, y_coords, marker='o', linestyle='-', color='firebrick')

    ax.set_xticks([d['time'] for d in data['data']])
    ax.set_xticklabels([str(d['time']) for d in data['data']])
    ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.grid(True, which='both', linestyle=':', linewidth=0.8)

def plot_single_heatmap(ax, scores, grid_shape, title, cmap, norm):
    ax.set_title(title, fontweight='bold')
    if not scores:
        logger.warning(f"No scores for heatmap '{title}', skipping."); ax.axis('off'); return
    
    heatmap = np.full(grid_shape, np.nan, dtype=float)
    for (r, c), score in scores:
        center_r, center_c = r + WINDOW_SIZE // 2, c + WINDOW_SIZE // 2
        if 0 <= center_r < grid_shape[0] and 0 <= center_c < grid_shape[1]:
            heatmap[center_r, center_c] = score

    ax.imshow(heatmap, cmap=cmap, norm=norm, interpolation='nearest', origin='upper')
    ax.set_xticks([]); ax.set_yticks([])

# --- Figure Generation Functions ---

def create_combined_summary_plot(eval_dirs, output_file):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=False, sharey=True)
    fig.supxlabel('Weight (0.0=Cellular, 1.0=Visual/Text)', y=0.04); fig.supylabel("Spearman's Rho", x=0.06)

    for i, eval_dir in enumerate(eval_dirs):
        tissue_name = os.path.basename(os.path.normpath(eval_dir)).title()
        summary_file = os.path.join(eval_dir, f"{tissue_name.lower()}_final_summary_report.txt")
        all_data = parse_summary_file(summary_file)
        if not all_data:
            logger.error(f"No summary data for {tissue_name}, skipping."); axes[0, i].axis('off'); axes[1, i].axis('off'); continue
        if 'Diversity' in all_data: plot_single_summary(axes[0, i], all_data['Diversity'], tissue_name)
        else: axes[0, i].axis('off')
        if 'Tumor' in all_data: plot_single_summary(axes[1, i], all_data['Tumor'], "")
        else: axes[1, i].axis('off')

    legend_elements = [Line2D([0], [0], color=c, lw=2.5, label=n, marker='o' if n=='SpatialFinder (ours)' else None, linestyle='-' if n=='SpatialFinder (ours)' else '--') for n, c in MODEL_COLORS.items()]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
    plt.tight_layout(rect=[0.07, 0.05, 1, 0.95]); plt.savefig(output_file, bbox_inches='tight', dpi=300); plt.close()
    logger.info(f"✅ Publication figure saved to: {output_file}")

def create_combined_topk_plot(eval_dirs, output_file):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=False, sharey=True)
    for i, eval_dir in enumerate(eval_dirs):
        tissue_name = os.path.basename(os.path.normpath(eval_dir))
        eval_path_unified = os.path.join(eval_dir, f"{tissue_name}_evaluations"); baseline_dir = os.path.join(eval_dir, "baselines")
        unified_div, _ = find_unified_model_data('diversity', eval_path_unified); conch_div = load_baseline_data(baseline_dir, 'conch', 'diversity'); plip_div = load_baseline_data(baseline_dir, 'plip', 'diversity'); musk_div, _ = find_unified_model_data('diversity', eval_path_unified, specified_weight=1.0)
        plot_single_topk_comparison(axes[0, i], {'SpatialFinder (ours)': unified_div, 'CONCH': conch_div, 'PLIP': plip_div, 'MUSK': musk_div}, tissue_name.title())
        if tissue_name.lower() == 'kidney': axes[1, i].axis('off'); continue
        unified_tumor, _ = find_unified_model_data('tumor', eval_path_unified); conch_tumor = load_baseline_data(baseline_dir, 'conch', 'tumor'); plip_tumor = load_baseline_data(baseline_dir, 'plip', 'tumor'); musk_tumor, _ = find_unified_model_data('tumor', eval_path_unified, specified_weight=1.0)
        plot_single_topk_comparison(axes[1, i], {'SpatialFinder (ours)': unified_tumor, 'CONCH': conch_tumor, 'PLIP': plip_tumor, 'MUSK': musk_tumor}, "")

    if axes.any(): axes[0, 0].set_ylabel('Top-K Overlap (%)'); axes[1, 0].set_ylabel('Top-K Overlap (%)')
    fig.supxlabel('Top-K Value', y=0.02)
    legend_elements = [Line2D([0], [0], color=c, lw=2.5, label=n, marker='o') for n, c in MODEL_COLORS.items()]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(legend_elements), frameon=False)
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95]); plt.savefig(output_file, bbox_inches='tight', dpi=300); plt.close()
    logger.info(f"✅ Combined Top-K figure saved to: {output_file}")

def create_combined_k_curves_plot(eval_dirs, output_file):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=False, sharey=True)
    for i, eval_dir in enumerate(eval_dirs):
        tissue_name = os.path.basename(os.path.normpath(eval_dir)); base_path = os.path.join(eval_dir, f"{tissue_name}_evaluations")
        diversity_res, diversity_k = parse_k_curve_data(os.path.join(base_path, "diversity_sweep"))
        plot_single_k_curve(axes[0, i], diversity_res, diversity_k, tissue_name.title())
        if tissue_name.lower() == 'kidney': axes[1, i].axis('off'); continue
        tumor_res, tumor_k = parse_k_curve_data(os.path.join(base_path, "text_weight_sweep"))
        plot_single_k_curve(axes[1, i], tumor_res, tumor_k, "")
    if axes.any(): axes[0, 0].set_ylabel('IoU Score'); axes[1, 0].set_ylabel('IoU Score')
    fig.supxlabel('Weight (0.0=Cellular, 1.0=Visual/Text)', y=0.02)
    desired_k_values = [10, 50, 100, 500, 1000]
    palette = sns.color_palette("viridis", n_colors=len(desired_k_values))
    legend_elements = [Line2D([0], [0], color=palette[i], lw=2.5, label=f'IoU @ {k}') for i, k in enumerate(desired_k_values)]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=len(legend_elements), frameon=False)
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95]); plt.savefig(output_file, bbox_inches='tight', dpi=300); plt.close()
    logger.info(f"✅ Combined K-curves figure saved to: {output_file}")

def create_combined_ablation_plot(eval_dirs, output_file):
    """Creates a 3x4 grid of ablation plots, ensuring a unified time scale per column."""
    fig, axes = plt.subplots(3, 4, figsize=(20, 15), sharey=False) 
    
    # --- Load all annotation data first to create a consistent color scheme ---
    tissue_names = [os.path.basename(os.path.normpath(d)) for d in eval_dirs]
    all_annotation_dfs = {
        name: load_annotation_data_for_tissue(name) for name in tissue_names
    }
    color_map, ordered_cell_types = get_cell_type_styling(all_annotation_dfs)

    for i, eval_dir in enumerate(eval_dirs):
        tissue_name = os.path.basename(os.path.normpath(eval_dir))
        
        max_duration = FULL_DURATIONS.get(tissue_name.lower())
        if not max_duration:
            logger.warning(f"Full duration not found for {tissue_name}, disabling column.")
            for row in range(3): axes[row, i].axis('off')
            continue

        ablation_summary_file = os.path.join(eval_dir, 'ablations_output', f"{tissue_name}_ablation_summary.md")
        all_data = parse_ablation_data(ablation_summary_file, tissue_name)
        
        if not all_data:
            logger.error(f"No ablation data for {tissue_name}, skipping."); 
            for row in range(3): axes[row, i].axis('off')
            continue

        # Row 0: Diversity Ablation
        if 'Diversity' in all_data:
            plot_single_ablation(axes[0, i], all_data['Diversity'], all_data['Diversity']['k_values'], tissue_name.title(), tissue_name)
        else: 
            axes[0, i].axis('off')

        # Row 1: Tumor Ablation
        if tissue_name.lower() == 'kidney': 
            axes[1, i].axis('off') # This is the empty slot for the legend
        elif 'Tumor' in all_data:
            plot_single_ablation(axes[1, i], all_data['Tumor'], all_data['Tumor']['k_values'], "", tissue_name)
        else: 
            axes[1, i].axis('off')
            
        # Row 2: Binned Annotation Counts
        annotation_df = all_annotation_dfs.get(tissue_name)
        plot_single_binned_annotations(axes[2, i], annotation_df, max_duration, color_map, ordered_cell_types)
        axes[2, i].set_xlabel('Annotation Time (min)')

        # Unify x-axis limits for the entire column to align time scales
        for row_ax in axes[:, i]:
            row_ax.set_xlim(0, max_duration + 1)

    if axes.any(): 
        axes[0, 0].set_ylabel('Top-K Overlap (%)')
        axes[1, 0].set_ylabel('Top-K Overlap (%)')
        axes[2, 0].set_ylabel('Annotation Counts')
        
    # --- Create Legends ---
    # Top-K Legend
    desired_k_values = [100, 500, 1000]
    palette = sns.color_palette("viridis", n_colors=len(desired_k_values))
    top_k_legend_elements = [Line2D([0], [0], color=palette[i], lw=2.5, label=f'Overlap @ {k}') for i, k in enumerate(desired_k_values)]
    fig.legend(handles=top_k_legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=len(top_k_legend_elements), frameon=False)

    # Cell Type Legend in the empty plot
    kidney_axis_for_legend = axes[1, 3]
    cell_type_legend_elements = [Line2D([0], [0], color=color_map[c], lw=4, label=c) for c in ordered_cell_types]
    kidney_axis_for_legend.legend(handles=cell_type_legend_elements, loc='center', title='Cell Types', frameon=True, fontsize=14)
    kidney_axis_for_legend.axis('off')
    plt.tight_layout(rect=[0.05, 0.0, 1, 0.95]); 
    plt.savefig(output_file, bbox_inches='tight', dpi=300); 
    plt.close()
    logger.info(f"✅ Combined Ablation figure saved to: {output_file}")

def create_combined_ablation_rho_plot(eval_dirs, output_file):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=False, sharey=False)
    for i, eval_dir in enumerate(eval_dirs):
        tissue_name = os.path.basename(os.path.normpath(eval_dir))
        ablation_summary_file = os.path.join(eval_dir, 'ablations_output', f"{tissue_name}_ablation_summary.md")
        all_data = parse_ablation_data(ablation_summary_file, tissue_name)
        if not all_data:
            logger.error(f"No ablation data for {tissue_name}, skipping."); axes[0, i].axis('off'); axes[1, i].axis('off'); continue
        if 'Diversity' in all_data:
            plot_single_ablation_rho(axes[0, i], all_data['Diversity'], tissue_name.title())
        else: axes[0, i].axis('off')
        if tissue_name.lower() == 'kidney': axes[1, i].axis('off'); continue
        if 'Tumor' in all_data:
            plot_single_ablation_rho(axes[1, i], all_data['Tumor'], "")
        else: axes[1, i].axis('off')
    if axes.any(): axes[0, 0].set_ylabel("Spearman's Rho"); axes[1, 0].set_ylabel("Spearman's Rho")
    fig.supxlabel('Annotation Time (min)', y=0.02)
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95]); plt.savefig(output_file, bbox_inches='tight', dpi=300); plt.close()
    logger.info(f"✅ Combined Ablation Rho figure saved to: {output_file}")

def create_heatmap_comparison_figures(eval_dirs, output_dir):
    """Creates a 2x2 comparison figure for each tissue."""
    for eval_dir in eval_dirs:
        tissue_name = os.path.basename(os.path.normpath(eval_dir))
        logger.info(f"--- Generating heatmap comparison for {tissue_name} ---")

        is_kidney = (tissue_name.lower() == 'kidney')
        rows, height = (1, 5) if is_kidney else (2, 10)
        fig, axes = plt.subplots(rows, 2, figsize=(12, height), sharex=True, sharey=True)
        
        # --- Get Grid Shape ---
        patch_zarr_path = f"data/cell_data/{tissue_name}/patch_tiles.zarr"
        if not os.path.exists(patch_zarr_path):
            logger.error(f"Patch Zarr not found at '{patch_zarr_path}', skipping heatmap for {tissue_name}.")
            continue
        grid_shape = zarr.open(patch_zarr_path, mode='r').shape[:2]

        # --- Diversity Plots ---
        _, best_div_weight = find_unified_model_data('diversity', os.path.join(eval_dir, f"{tissue_name}_evaluations"))
        gt_div_scores = parse_ranking_file(os.path.join(eval_dir, f"{tissue_name}_ground_truth", "gene_derived_diversity", "gene_derived_ranking.txt"))
        pred_div_scores = parse_ranking_file(os.path.join(eval_dir, f"{tissue_name}_sweep_outputs", f"diversity-visual-weight-{best_div_weight}", "ranked_by_cell_diversity", "ranking.txt"))
        
        all_div_scores = [s[1] for s in gt_div_scores] + [s[1] for s in pred_div_scores]
        div_norm = Normalize(vmin=min(all_div_scores) if all_div_scores else 0, vmax=max(all_div_scores) if all_div_scores else 1)
        
        plot_single_heatmap(axes[0] if is_kidney else axes[0, 0], gt_div_scores, grid_shape, "Diversity (Ground Truth)", 'viridis', div_norm)
        plot_single_heatmap(axes[1] if is_kidney else axes[0, 1], pred_div_scores, grid_shape, "Diversity (Prediction)", 'viridis', div_norm)

        # --- Tumor Plots (if not kidney) ---
        if not is_kidney:
            _, best_tumor_weight = find_unified_model_data('tumor', os.path.join(eval_dir, f"{tissue_name}_evaluations"))
            gt_tumor_scores = parse_ranking_file(os.path.join(eval_dir, f"{tissue_name}_ground_truth", "gene_based_tumor", "ranked_by_tumor_cell_count", "ranking.txt"))
            pred_tumor_scores = parse_ranking_file(os.path.join(eval_dir, f"{tissue_name}_sweep_outputs", f"text-weight-{best_tumor_weight}", "ranked_by_conditional_intensity", "ranking.txt"))
            
            all_tumor_scores = [s[1] for s in gt_tumor_scores] + [s[1] for s in pred_tumor_scores]
            tumor_norm = Normalize(vmin=min(all_tumor_scores) if all_tumor_scores else 0, vmax=max(all_tumor_scores) if all_tumor_scores else 1)

            plot_single_heatmap(axes[1, 0], gt_tumor_scores, grid_shape, "Tumor (Ground Truth)", 'magma', tumor_norm)
            plot_single_heatmap(axes[1, 1], pred_tumor_scores, grid_shape, "Tumor (Prediction)", 'magma', tumor_norm)
        
        fig.suptitle(tissue_name.title(), fontsize=24, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        output_file = os.path.join(output_dir, f"heatmap_comparison_{tissue_name}.png")
        plt.savefig(output_file, bbox_inches='tight', dpi=300); plt.close()
        logger.info(f"✅ Heatmap comparison figure saved to: {output_file}")
def create_combined_chronology_plot(output_file):
    """
    Generates a single row of four timestamp graphs for different tissues.
    """
    tissue_names = ['colon', 'lung', 'prostate', 'kidney']
    fig, axes = plt.subplots(1, 4, figsize=(24, 8), sharey=True)  # Increased height for more space
    
    # Set common labels
    fig.supylabel('Number of Annotations', x=0.07, fontsize=20)
    fig.supxlabel('Time (minutes from start)', y=0.15, fontsize=20)  # Raised y position
    
    # --- Data Loading and Processing ---
    all_cell_types = set()
    all_dfs = {}
    for tissue in tissue_names:
        h5_path = f'data/preprocessing/annotations/raw/{tissue}.tiff.h5'
        if not os.path.exists(h5_path):
            logger.warning(f"Annotation file not found for {tissue}, skipping: {h5_path}")
            all_dfs[tissue] = pd.DataFrame()
            continue
        
        records = []
        try:
            with h5py.File(h5_path, 'r') as f:
                h5_key = 'user_annotation/nuclei_annotations'
                if h5_key in f:
                    json_string = f[h5_key][()]
                    if isinstance(json_string, bytes):
                        json_string = json_string.decode('utf-8')
                    annotations_data = json.loads(json_string)
                    for item_data in annotations_data.values():
                        if item_data.get('cell_class') and item_data.get('datetime'):
                            records.append({
                                'cell_class': item_data['cell_class'],
                                'datetime': item_data['datetime']
                            })
        except Exception as e:
            logger.error(f"Error reading HDF5 file for {tissue}: {e}")
            all_dfs[tissue] = pd.DataFrame()
            continue

        if not records:
            all_dfs[tissue] = pd.DataFrame()
            continue

        df = pd.DataFrame(records)
        df['datetime'] = pd.to_datetime(df['datetime'])
        all_cell_types.update(df['cell_class'].unique())
        all_dfs[tissue] = df

    # --- Color mapping ---
    palette = sns.color_palette("tab20", n_colors=len(all_cell_types))
    color_map = {cell_type: color for cell_type, color in zip(sorted(list(all_cell_types)), palette)}

    # Override colors for specific cell classes and set meaningful ordering
    negative_types = [ct for ct in all_cell_types if 'negative' in ct.lower()]
    tumor_types = [ct for ct in all_cell_types if 'tumor' in ct.lower()]
    remaining_types = [ct for ct in sorted(list(all_cell_types)) if ct not in negative_types + tumor_types]

    ordered_cell_types = negative_types + tumor_types + remaining_types

    # Apply color overrides
    for ct in negative_types:
        color_map[ct] = 'gray'
    for ct in tumor_types:
        color_map[ct] = 'red'

    # --- Plotting loop (with independent axes) ---
    for i, tissue in enumerate(tissue_names):
        ax = axes[i]
        df = all_dfs.get(tissue)

        ax.set_title(tissue.title(), fontweight='bold', fontsize=22)
        ax.grid(True, which='both', linestyle=':', linewidth=0.8)

        if df is None or df.empty:
            ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=18)
            ax.set_xticks([])
            if i > 0:
                ax.set_yticks([])
            continue

        # --- Local processing for each tissue ---
        df['datetime_minute'] = df['datetime'].dt.floor('min')
        start_time = df['datetime_minute'].min()
        df['elapsed_minutes'] = ((df['datetime_minute'] - start_time).dt.total_seconds() / 60).astype(int)
        
        minute_counts = df.groupby(['elapsed_minutes', 'cell_class']).size().unstack(fill_value=0)
        
        for cell_type in all_cell_types:
            if cell_type not in minute_counts.columns:
                minute_counts[cell_type] = 0
        
        max_minutes_local = minute_counts.index.max()
        minute_counts = minute_counts.reindex(range(max_minutes_local + 1), fill_value=0)

        # --- Plotting ---
        minute_counts[ordered_cell_types].plot(
            kind='bar', stacked=True, ax=ax, width=0.8, 
            color=[color_map[c] for c in ordered_cell_types],
            legend=False
        )
        
        # --- X-axis formatting (local) ---
        tick_interval = 5
        tick_positions = np.arange(0, max_minutes_local + tick_interval, tick_interval)
        ax.set_xticks([pos for pos in tick_positions if pos <= max_minutes_local])
        ax.set_xticklabels([str(int(t)) for t in tick_positions if t <= max_minutes_local], rotation=45, ha='right', fontsize=14)
        ax.set_xlabel('')

    # --- Legend and Layout ---
    legend_elements = [Line2D([0], [0], color=color_map[c], lw=4, label=c) for c in ordered_cell_types]
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0), ncol=min(len(legend_elements), 6), frameon=False, fontsize=18)

    fig.subplots_adjust(bottom=0.3, top=0.9)
    
    plt.savefig(output_file, bbox_inches='tight', dpi=300)
    plt.close()
    logger.info(f"✅ Combined chronology plot saved to: {output_file}")
def get_cell_type_styling(tissue_dfs):
    """Generates a consistent color map and ordering for cell types across tissues."""
    all_cell_types = set()
    for df in tissue_dfs.values():
        if df is not None and 'cell_class' in df.columns:
            all_cell_types.update(df['cell_class'].unique())

    palette = sns.color_palette("tab20", n_colors=len(all_cell_types))
    color_map = {cell_type: color for cell_type, color in zip(sorted(list(all_cell_types)), palette)}

    # Override colors for specific cell classes and set meaningful ordering
    negative_types = [ct for ct in all_cell_types if 'negative' in ct.lower()]
    tumor_types = [ct for ct in all_cell_types if 'tumor' in ct.lower()]
    remaining_types = [ct for ct in sorted(list(all_cell_types)) if ct not in negative_types + tumor_types]

    ordered_cell_types = negative_types + tumor_types + remaining_types

    # Apply color overrides
    for ct in negative_types:
        color_map[ct] = 'gray'
    for ct in tumor_types:
        color_map[ct] = 'red'

    return color_map, ordered_cell_types

def load_annotation_data_for_tissue(tissue_name):
    """Loads and processes annotation data for a single tissue."""
    h5_path = f'data/preprocessing/annotations/raw/{tissue_name}.tiff.h5'
    if not os.path.exists(h5_path):
        logger.warning(f"Annotation file not found for {tissue_name}, skipping: {h5_path}")
        return None

    records = []
    try:
        with h5py.File(h5_path, 'r') as f:
            h5_key = 'user_annotation/nuclei_annotations'
            if h5_key in f:
                json_string = f[h5_key][()]
                if isinstance(json_string, bytes):
                    json_string = json_string.decode('utf-8')
                annotations_data = json.loads(json_string)
                for item_data in annotations_data.values():
                    if item_data.get('cell_class') and item_data.get('datetime'):
                        records.append({
                            'cell_class': item_data['cell_class'],
                            'datetime': item_data['datetime']
                        })
    except Exception as e:
        logger.error(f"Error reading HDF5 file for {tissue_name}: {e}")
        return None

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df['datetime'] = pd.to_datetime(df['datetime'])
    return df

def plot_single_binned_annotations(ax, df, max_duration, color_map, ordered_cell_types, bin_size=5):
    """Plots annotation counts in regular time bins, stacked by cell type."""
    if df is None or df.empty:
        ax.text(0.5, 0.5, 'No Annotation Data', ha='center', va='center', fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
        return

    df = df.copy()
    df['datetime_minute'] = df['datetime'].dt.floor('min')
    start_time = df['datetime_minute'].min()
    df['elapsed_minutes'] = ((df['datetime_minute'] - start_time).dt.total_seconds() / 60).astype(int)

    # Create regular bins and their centers
    bins = np.arange(0, max_duration + bin_size, bin_size)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    
    df['time_bin'] = pd.cut(df['elapsed_minutes'], bins=bins, right=True, labels=bin_centers, include_lowest=True)
    
    if df['time_bin'].isna().all():
        logger.warning("All time_bin values are NaN after binning. Check elapsed_minutes calculation.")
        binned_counts = pd.DataFrame(columns=ordered_cell_types)
    else:
        binned_counts = df.groupby(['time_bin', 'cell_class']).size().unstack(fill_value=0)

    # Ensure all cell types are columns and all bins are in the index
    for cell_type in ordered_cell_types:
        if cell_type not in binned_counts.columns:
            binned_counts[cell_type] = 0
    binned_counts = binned_counts.reindex(bin_centers, fill_value=0)

    # Plot stacked bars
    bottom = np.zeros(len(bin_centers))
    for cell_type in ordered_cell_types:
        counts = binned_counts[cell_type].values
        ax.bar(bin_centers, counts, bottom=bottom, color=color_map[cell_type],
               width=bin_size * 0.8, align='center', label=cell_type)
        bottom += counts

    ax.grid(True, which='major', axis='y', linestyle=':', linewidth=0.8)
    ax.set_xticks(bins)
    ax.set_xticklabels([str(b) for b in bins], rotation=45, ha='right')
def main(): 
    parser = argparse.ArgumentParser(description="Generate publication-quality, combined figures from evaluation results.")
    parser.add_argument(
        "--figure_type", required=True, choices=['combined_topk', 'summary_rho', 'combined_k_curves', 'combined_ablation', 'combined_ablation_rho', 'heatmap_comparison', 'combined_chronology'],
        help="The type of figure to generate."
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Path to save the final combined PNG figures."
    )
    args = parser.parse_args()
    
    default_eval_dirs = ['data/evaluations/colon', 'data/evaluations/lung', 'data/evaluations/prostate', 'data/evaluations/kidney']
    
    # This check is not relevant for the chronology plot, so we might bypass it.
    if args.figure_type != 'combined_chronology':
        missing_dirs = [d for d in default_eval_dirs if not os.path.isdir(d)]
        if missing_dirs:
            logger.error(f"The following required evaluation directories were not found: {missing_dirs}")
            sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.figure_type == 'combined_topk':
        create_combined_topk_plot(default_eval_dirs, os.path.join(args.output_dir, "combined_topk.png"))
    elif args.figure_type == 'summary_rho':
        create_combined_summary_plot(default_eval_dirs, os.path.join(args.output_dir, "combined_summary_rho.png"))
    elif args.figure_type == 'combined_k_curves':
        create_combined_k_curves_plot(default_eval_dirs, os.path.join(args.output_dir, "combined_k_curves.png"))
    elif args.figure_type == 'combined_ablation':
        create_combined_ablation_plot(default_eval_dirs, os.path.join(args.output_dir, "combined_ablation_overlap.png"))
    elif args.figure_type == 'combined_ablation_rho':
        create_combined_ablation_rho_plot(default_eval_dirs, os.path.join(args.output_dir, "combined_ablation_rho.png"))
    elif args.figure_type == 'heatmap_comparison':
        create_heatmap_comparison_figures(default_eval_dirs, args.output_dir)
    elif args.figure_type == 'combined_chronology':
        create_combined_chronology_plot(os.path.join(args.output_dir, "combined_chronology.png"))

if __name__ == "__main__":
    main()
