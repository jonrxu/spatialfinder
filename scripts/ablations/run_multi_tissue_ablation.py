"""
Multi-Tissue Hyperparameter Ablation Study

Runs hyperparameter ablations across ALL tissues to demonstrate
cross-tissue generalization (Reviewer 1 response).

This validates that our hyperparameter choices are robust across
different tissue types (colon, kidney, lung, prostate).
"""

import argparse
import subprocess
import os
import json
import sys
import logging
from collections import defaultdict
import numpy as np
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

# Tissue configurations
TISSUES = {
    'colon': {
        'tissue_dir': 'data/cell_data/colon',
        'gt_diversity': 'data/evaluations/colon/colon_ground_truth/gene_derived_diversity/gene_derived_ranking.txt',
        'gt_tumor': 'data/evaluations/colon/colon_ground_truth/gene_based_tumor/ranked_by_tumor_cell_count/ranking.txt'
    },
    'kidney': {
        'tissue_dir': 'data/cell_data/kidney',
        'gt_diversity': 'data/evaluations/kidney/kidney_ground_truth/gene_derived_diversity/gene_derived_ranking.txt',
        'gt_tumor': 'data/evaluations/kidney/kidney_ground_truth/gene_based_tumor/ranked_by_tumor_cell_count/ranking.txt'
    },
    'lung': {
        'tissue_dir': 'data/cell_data/lung',
        'gt_diversity': 'data/evaluations/lung/lung_ground_truth/gene_derived_diversity/gene_derived_ranking.txt',
        'gt_tumor': 'data/evaluations/lung/lung_ground_truth/gene_based_tumor/ranked_by_tumor_cell_count/ranking.txt'
    },
    'prostate': {
        'tissue_dir': 'data/cell_data/prostate',
        'gt_diversity': 'data/evaluations/prostate/prostate_ground_truth/gene_derived_diversity/gene_derived_ranking.txt',
        'gt_tumor': 'data/evaluations/prostate/prostate_ground_truth/gene_based_tumor/ranked_by_tumor_cell_count/ranking.txt'
    }
}
def run_tissue_ablation(tissue_name, config, ablation_type, output_base_dir, skip_tumor=False):
    """Run ablation for a single tissue."""
    tissue_config = TISSUES[tissue_name]
    output_dir = os.path.join(output_base_dir, tissue_name, f"{ablation_type}_ablation")
    
    # Check if ground truth files exist
    if not os.path.exists(tissue_config['gt_diversity']):
        logger.warning(f"Ground truth diversity not found for {tissue_name}, skipping.")
        return None
    
    cmd = [
        sys.executable, 'scripts/ablations/run_hyperparameter_ablation.py',
        '--tissue_dir', tissue_config['tissue_dir'],
        '--output_dir', output_dir,
        '--gt_diversity_ranking', tissue_config['gt_diversity'],
    ]
    
    # Add tumor ranking if available
    if not skip_tumor and os.path.exists(tissue_config['gt_tumor']):
        cmd.extend(['--gt_tumor_ranking', tissue_config['gt_tumor']])
    else:
        cmd.append('--skip_tumor')
    
    # Add ablation type flag
    cmd.append(f'--{ablation_type}_only')
    
    logger.info(f"Running {ablation_type} ablation for {tissue_name}...")
    log_file = os.path.join(output_base_dir, f"log_{tissue_name}_{ablation_type}.txt")
    
    try:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, 'w') as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, text=True)
        logger.info(f"Completed {ablation_type} ablation for {tissue_name}.")
        
        # Load and return results
        results_file = os.path.join(output_dir, "hyperparameter_ablation_results.json")
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                return json.load(f)
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed for {tissue_name}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error loading results for {tissue_name}: {e}")
        return None
    
    return None
def aggregate_results(all_tissue_results, ablation_type):
    """Aggregate results across tissues to compute mean and std."""
    aggregated = defaultdict(lambda: {'diversity_rho': [], 'tumor_rho': [], 'diversity_overlap': [], 'tumor_overlap': []})
    
    for tissue_name, results in all_tissue_results.items():
        if results is None:
            continue
        for result in results:
            config = result.get('config', {})
            
            # Create config key based on ablation type
            if ablation_type == 'umap_dims':
                key = f"umap{config.get('umap_dims', 30)}"
            elif ablation_type == 'stride':
                key = f"stride{config.get('stride', 1)}"
            elif ablation_type == 'quantile':
                key = f"q{config.get('quantile', 0.9)}"
            elif ablation_type == 'exponent':
                key = f"exp{int(config.get('exponent', 10))}"
            else:
                key = str(config)
            
            # Extract metrics
            div_data = result.get('diversity', {})
            tumor_data = result.get('tumor', {})
            
            if div_data and 'error' not in div_data:
                rho = div_data.get('spearman_correlation', {}).get('rho')
                overlap = div_data.get('top_k_overlap', {}).get('100')
                if rho is not None:
                    aggregated[key]['diversity_rho'].append(rho)
                if overlap is not None:
                    aggregated[key]['diversity_overlap'].append(overlap)
            
            if tumor_data and 'error' not in tumor_data:
                rho = tumor_data.get('spearman_correlation', {}).get('rho')
                overlap = tumor_data.get('top_k_overlap', {}).get('100')
                if rho is not None:
                    aggregated[key]['tumor_rho'].append(rho)
                if overlap is not None:
                    aggregated[key]['tumor_overlap'].append(overlap)
    
    return aggregated
def generate_cross_tissue_summary(aggregated, output_file, ablation_type):
    """Generate a summary table with cross-tissue mean ± std."""
    with open(output_file, 'w') as f:
        f.write(f"# Cross-Tissue {ablation_type.upper()} Ablation Summary\n\n")
        f.write("Results aggregated across colon, kidney, lung, and prostate tissues.\n\n")
        
        f.write("## Diversity Benchmark (Mean ± Std across tissues)\n\n")
        f.write(f"| {ablation_type.capitalize()} | Spearman ρ | Overlap@100 | N |\n")
        f.write("|---|---|---|---|\n")
        
        for key in sorted(aggregated.keys()):
            data = aggregated[key]
            rhos = data['diversity_rho']
            overlaps = data['diversity_overlap']
            n = len(rhos)
            
            if rhos:
                rho_mean, rho_std = np.mean(rhos), np.std(rhos)
                rho_str = f"{rho_mean:.3f} ± {rho_std:.3f}"
            else:
                rho_str = "N/A"
            
            if overlaps:
                overlap_mean, overlap_std = np.mean(overlaps), np.std(overlaps)
                overlap_str = f"{overlap_mean:.1f}% ± {overlap_std:.1f}%"
            else:
                overlap_str = "N/A"
            
            f.write(f"| {key} | {rho_str} | {overlap_str} | {n} |\n")
        
        f.write("\n## Tumor Benchmark (Mean ± Std across tissues)\n\n")
        f.write(f"| {ablation_type.capitalize()} | Spearman ρ | Overlap@100 | N |\n")
        f.write("|---|---|---|---|\n")
        
        for key in sorted(aggregated.keys()):
            data = aggregated[key]
            rhos = data['tumor_rho']
            overlaps = data['tumor_overlap']
            n = len(rhos)
            
            if rhos:
                rho_mean, rho_std = np.mean(rhos), np.std(rhos)
                rho_str = f"{rho_mean:.3f} ± {rho_std:.3f}"
            else:
                rho_str = "N/A"
            
            if overlaps:
                overlap_mean, overlap_std = np.mean(overlaps), np.std(overlaps)
                overlap_str = f"{overlap_mean:.1f}% ± {overlap_std:.1f}%"
            else:
                overlap_str = "N/A"
            
            f.write(f"| {key} | {rho_str} | {overlap_str} | {n} |\n")
    
    logger.info(f"Cross-tissue summary saved to: {output_file}")
def main():
    parser = argparse.ArgumentParser(description="Run hyperparameter ablations across all tissues.")
    parser.add_argument("--output_dir", default="data/evaluations/cross_tissue_ablations",
                        help="Base output directory for all ablation results.")
    parser.add_argument("--ablation_type", choices=['umap_dims', 'stride', 'quantile', 'exponent', 'all'],
                        default='all', help="Which ablation to run.")
    parser.add_argument("--skip_tumor", action='store_true', help="Skip tumor benchmarks.")
    parser.add_argument("--tissues", nargs='+', default=['colon', 'kidney', 'lung', 'prostate'],
                        help="Which tissues to run (default: all).")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    ablation_types = ['umap_dims', 'stride', 'quantile', 'exponent'] if args.ablation_type == 'all' else [args.ablation_type]
    
    for ablation_type in ablation_types:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running {ablation_type.upper()} ablation across all tissues")
        logger.info(f"{'='*60}\n")
        
        all_tissue_results = {}
        
        for tissue in args.tissues:
            if tissue not in TISSUES:
                logger.warning(f"Unknown tissue: {tissue}, skipping.")
                continue
            
            results = run_tissue_ablation(tissue, TISSUES[tissue], ablation_type, args.output_dir, args.skip_tumor)
            all_tissue_results[tissue] = results
        
        # Aggregate and summarize
        aggregated = aggregate_results(all_tissue_results, ablation_type)
        summary_file = os.path.join(args.output_dir, f"cross_tissue_{ablation_type}_summary.md")
        generate_cross_tissue_summary(aggregated, summary_file, ablation_type)
    
    logger.info("\n🎉 Multi-tissue ablation study complete!")
if __name__ == "__main__":
    main()

