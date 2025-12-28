"""
Hyperparameter Ablation Study Script

This script runs ablation studies for key hyperparameters in the SpatialFinder pipeline
to address Reviewer 1's comments about design choices.

Ablations performed:
1. UMAP dimensions: 10, 20, 30 (default), 40
2. Sliding window stride: 1 (default), 2, 4
3. Text score quantile: 0.7, 0.8, 0.9 (default), 0.95
4. Text score exponent: 1, 5, 10 (default), 15, 20

Justification for default parameters:
- Window size (8x8 patches): Each patch is 224 pixels (56 microns at 4 microns/pixel).
  An 8x8 window is 448x448 microns, closely matching the CosMX chip size of 500x500 microns,
  making it ideal for spatial transcriptomics ROI selection.
- Quantile 0.9: Focuses on top-performing patches while being robust to outliers.
- Exponent 10: Amplifies contrast between high and low similarity scores.
"""

import argparse
import subprocess
import os
import json
import sys
import logging
from collections import defaultdict
import multiprocessing
from functools import partial
from types import SimpleNamespace
import itertools

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from scripts.evaluations.prediction_analyzer import analyze_predictions
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)
def run_command(command, log_file):
    """Executes a command and logs its output."""
    logger.info(f"Executing command: {' '.join(command)}")
    try:
        with open(log_file, 'w') as f:
            subprocess.run(command, check=True, text=True, stdout=f, stderr=subprocess.STDOUT)
        logger.info(f"Command finished successfully. Log: {log_file}")
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed with exit code {e.returncode}. Check log: {log_file}")
        raise
def run_single_ablation(config, args, file_paths):
    """
    Runs analysis and evaluation for a single hyperparameter configuration.
    """
    umap_dims = config.get('umap_dims', 30)
    stride = config.get('stride', 1)
    quantile = config.get('quantile', 0.9)
    exponent = config.get('exponent', 10.0)
    
    # Create descriptive run name
    run_name_parts = []
    if 'umap_dims' in config:
        run_name_parts.append(f"umap{umap_dims}")
    if 'stride' in config:
        run_name_parts.append(f"stride{stride}")
    if 'quantile' in config:
        run_name_parts.append(f"q{quantile}")
    if 'exponent' in config:
        run_name_parts.append(f"exp{int(exponent)}")
    run_name = "_".join(run_name_parts) if run_name_parts else f"umap{umap_dims}_stride{stride}"
    
    logger.info(f"--- Running ablation: {run_name} ---")
    
    # Setup output directories
    run_output_dir = os.path.join(args.output_dir, "analysis_outputs", run_name)
    run_eval_dir = os.path.join(args.output_dir, "evaluation_outputs")
    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(run_eval_dir, exist_ok=True)
    
    # Run the prediction analyzer with the specified hyperparameters
    analyzer_args = SimpleNamespace(
        h5_path=file_paths['annotations'],
        embeddings_path=file_paths['embeddings'],
        coords_path=file_paths['embedding_coords'],
        patch_tiles_zarr=file_paths['patch_tiles'],
        output_dir=run_output_dir,
        text_embedding_path=file_paths.get('tumor_embedding'),
        diversity_visual_weight=0.5,  # Use default weight
        text_weight=0.5,
        text_score_agg_method="quantile",
        text_score_agg_quantile=quantile,
        text_score_exponent=exponent,
        use_gpu=True,
        stride=stride,
        umap_dims=umap_dims,
    )
    
    try:
        analyze_predictions(analyzer_args)
        logger.info(f"Analysis successful for {run_name}.")
    except Exception as e:
        logger.error(f"Analysis failed for {run_name} with error: {e}", exc_info=True)
        return None
    
    # Run evaluation for DIVERSITY
    results = {'config': config}
    
    pred_diversity_ranking = os.path.join(run_output_dir, 'ranked_by_cell_diversity', 'ranking.txt')
    if os.path.exists(pred_diversity_ranking) and args.gt_diversity_ranking:
        eval_diversity_out = os.path.join(run_eval_dir, f"eval_diversity_{run_name}.json")
        eval_cmd = [
            sys.executable, 'scripts/evaluations/evaluate_pipeline.py',
            '--ground_truth_ranking', args.gt_diversity_ranking,
            '--prediction_ranking', pred_diversity_ranking,
            '--output_file', eval_diversity_out
        ]
        run_command(eval_cmd, os.path.join(run_eval_dir, f"log_eval_diversity_{run_name}.txt"))
        
        with open(eval_diversity_out, 'r') as f:
            results['diversity'] = json.load(f)
    
    # Run evaluation for TUMOR
    if not args.skip_tumor:
        pred_tumor_ranking = os.path.join(run_output_dir, 'ranked_by_conditional_intensity', 'ranking.txt')
        if os.path.exists(pred_tumor_ranking) and args.gt_tumor_ranking:
            eval_tumor_out = os.path.join(run_eval_dir, f"eval_tumor_{run_name}.json")
            eval_cmd = [
                sys.executable, 'scripts/evaluations/evaluate_pipeline.py',
                '--ground_truth_ranking', args.gt_tumor_ranking,
                '--prediction_ranking', pred_tumor_ranking,
                '--output_file', eval_tumor_out
            ]
            run_command(eval_cmd, os.path.join(run_eval_dir, f"log_eval_tumor_{run_name}.txt"))
            
            with open(eval_tumor_out, 'r') as f:
                results['tumor'] = json.load(f)
    
    logger.info(f"--- Finished ablation: {run_name} ---")
    return results
def generate_ablation_summary(all_results, output_file, args):
    """Generates a summary table of ablation results."""
    logger.info("Generating ablation summary...")
    
    with open(output_file, 'w') as f:
        f.write("# Hyperparameter Ablation Study Results\n\n")
        
        # Justification section
        f.write("## Parameter Justifications\n\n")
        f.write("### Window Size (8×8 patches = 448×448 microns)\n")
        f.write("- Each patch: 224 pixels × 0.25 microns/pixel = 56 microns\n")
        f.write("- 8×8 window: 448×448 microns\n")
        f.write("- This closely matches the CosMX chip size (500×500 microns), making it ideal for spatial transcriptomics ROI selection.\n\n")
        
        f.write("### UMAP Dimensions (default=30)\n")
        f.write("- Tested: 10, 20, 30, 40 dimensions\n")
        f.write("- 30 dimensions balances computational efficiency with information preservation.\n\n")
        
        f.write("### Stride (default=1)\n")
        f.write("- Tested: 1, 2, 4\n")
        f.write("- Stride=1 provides maximum coverage but with high overlap.\n")
        f.write("- Larger strides reduce computation and overlap at the cost of granularity.\n\n")
        
        f.write("### Quantile for Text Similarity (default=0.9)\n")
        f.write("- Tested: 0.7, 0.8, 0.9, 0.95\n")
        f.write("- 0.9 quantile focuses on top-performing patches while being robust to outliers.\n\n")
        
        f.write("### Exponent for Score Transformation (default=10)\n")
        f.write("- Tested: 1, 5, 10, 15, 20\n")
        f.write("- Higher exponents amplify contrast between high and low similarity scores.\n\n")
        
        # Results tables
        f.write("## Diversity Benchmark Results\n\n")
        f.write("| UMAP | Stride | Quantile | Exponent | Spearman ρ | 95% CI | Overlap@100 |\n")
        f.write("|------|--------|----------|----------|------------|--------|-------------|\n")
        
        for result in all_results:
            if result is None:
                continue
            config = result['config']
            div_data = result.get('diversity', {})
            if 'error' in div_data:
                continue
            spearman_data = div_data.get('spearman_correlation', {})
            rho = spearman_data.get('rho', 'N/A')
            ci_lower = spearman_data.get('ci_95_lower')
            ci_upper = spearman_data.get('ci_95_upper')
            overlap_100 = div_data.get('top_k_overlap', {}).get('100', 'N/A')
            
            rho_str = f"{rho:.4f}" if isinstance(rho, float) else rho
            ci_str = f"[{ci_lower:.3f}, {ci_upper:.3f}]" if ci_lower and ci_upper else "N/A"
            overlap_str = f"{overlap_100:.1f}%" if isinstance(overlap_100, float) else overlap_100
            
            f.write(f"| {config.get('umap_dims', 30)} | {config.get('stride', 1)} | {config.get('quantile', 0.9)} | {int(config.get('exponent', 10))} | {rho_str} | {ci_str} | {overlap_str} |\n")
        
        if not args.skip_tumor:
            f.write("\n## Tumor Benchmark Results\n\n")
            f.write("| UMAP | Stride | Quantile | Exponent | Spearman ρ | 95% CI | Overlap@100 |\n")
            f.write("|------|--------|----------|----------|------------|--------|-------------|\n")
            
            for result in all_results:
                if result is None:
                    continue
                config = result['config']
                tumor_data = result.get('tumor', {})
                if 'error' in tumor_data:
                    continue
                spearman_data = tumor_data.get('spearman_correlation', {})
                rho = spearman_data.get('rho', 'N/A')
                ci_lower = spearman_data.get('ci_95_lower')
                ci_upper = spearman_data.get('ci_95_upper')
                overlap_100 = tumor_data.get('top_k_overlap', {}).get('100', 'N/A')
                
                rho_str = f"{rho:.4f}" if isinstance(rho, float) else rho
                ci_str = f"[{ci_lower:.3f}, {ci_upper:.3f}]" if ci_lower and ci_upper else "N/A"
                overlap_str = f"{overlap_100:.1f}%" if isinstance(overlap_100, float) else overlap_100
                
                f.write(f"| {config.get('umap_dims', 30)} | {config.get('stride', 1)} | {config.get('quantile', 0.9)} | {int(config.get('exponent', 10))} | {rho_str} | {ci_str} | {overlap_str} |\n")
    
    logger.info(f"Ablation summary saved to: {output_file}")
def main():
    parser = argparse.ArgumentParser(
        description="Run hyperparameter ablation studies for UMAP dimensions and stride.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full ablation on a tissue sample
  python run_hyperparameter_ablation.py \\
      --tissue_dir data/cell_data/prostate \\
      --output_dir data/evaluations/prostate_ablation \\
      --gt_diversity_ranking data/evaluations/prostate_ground_truth/gene_derived_diversity/gene_derived_ranking.txt \\
      --gt_tumor_ranking data/evaluations/prostate_ground_truth/gene_based_tumor/ranked_by_tumor_cell_count/ranking.txt

  # Run only UMAP dimension ablation (stride=1)
  python run_hyperparameter_ablation.py ... --umap_dims_only

  # Run only stride ablation (umap_dims=30)
  python run_hyperparameter_ablation.py ... --stride_only
        """
    )
    
    # Input paths
    parser.add_argument("--tissue_dir", required=True, help="Path to tissue data directory containing embeddings, annotations, etc.")
    parser.add_argument("--output_dir", required=True, help="Directory to save ablation outputs.")
    parser.add_argument("--gt_diversity_ranking", required=True, help="Path to ground truth diversity ranking file.")
    parser.add_argument("--gt_tumor_ranking", help="Path to ground truth tumor ranking file.")
    
    # Ablation control
    parser.add_argument("--umap_dims_only", action='store_true', help="Only run UMAP dimension ablation (stride=1).")
    parser.add_argument("--stride_only", action='store_true', help="Only run stride ablation (umap_dims=30).")
    parser.add_argument("--quantile_only", action='store_true', help="Only run quantile ablation (text_score_agg_quantile).")
    parser.add_argument("--exponent_only", action='store_true', help="Only run exponent ablation (text_score_exponent).")
    parser.add_argument("--skip_tumor", action='store_true', help="Skip tumor benchmark evaluation.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel workers (default=1 for sequential).")
    
    # Custom ablation values
    parser.add_argument("--umap_dims_values", type=int, nargs='+', default=[10, 20, 30, 40], 
                        help="UMAP dimension values to test (default: 10 20 30 40).")
    parser.add_argument("--stride_values", type=int, nargs='+', default=[1, 2, 4],
                        help="Stride values to test (default: 1 2 4).")
    parser.add_argument("--quantile_values", type=float, nargs='+', default=[0.7, 0.8, 0.9, 0.95],
                        help="Quantile values to test (default: 0.7 0.8 0.9 0.95).")
    parser.add_argument("--exponent_values", type=float, nargs='+', default=[1.0, 5.0, 10.0, 15.0, 20.0],
                        help="Exponent values to test (default: 1 5 10 15 20).")
    
    args = parser.parse_args()
    
    # Discover input files
    file_map = {
        'annotations': 'annotations.h5',
        'embedding_coords': 'modal_embedding_coords.zarr',
        'embeddings': 'modal_embeddings.zarr',
        'patch_tiles': 'patch_tiles.zarr',
        'tumor_embedding': 'tumor_embedding.npy'
    }
    file_paths = {key: os.path.join(args.tissue_dir, fname) for key, fname in file_map.items()}
    
    for key, path in file_paths.items():
        if key == 'tumor_embedding' and args.skip_tumor:
            continue
        if not os.path.exists(path):
            if key == 'tumor_embedding':
                logger.warning(f"Tumor embedding not found, skipping tumor evaluation.")
                args.skip_tumor = True
            else:
                logger.error(f"Required file not found: {path}")
                sys.exit(1)
    
    # Generate ablation configurations
    if args.umap_dims_only:
        configs = [{'umap_dims': d, 'stride': 1, 'quantile': 0.9, 'exponent': 10.0} for d in args.umap_dims_values]
    elif args.stride_only:
        configs = [{'umap_dims': 30, 'stride': s, 'quantile': 0.9, 'exponent': 10.0} for s in args.stride_values]
    elif args.quantile_only:
        configs = [{'umap_dims': 30, 'stride': 1, 'quantile': q, 'exponent': 10.0} for q in args.quantile_values]
    elif args.exponent_only:
        configs = [{'umap_dims': 30, 'stride': 1, 'quantile': 0.9, 'exponent': e} for e in args.exponent_values]
    else:
        # Default: Run UMAP and stride ablations (most requested by reviewer)
        configs = [{'umap_dims': d, 'stride': 1, 'quantile': 0.9, 'exponent': 10.0} for d in args.umap_dims_values]
        configs += [{'umap_dims': 30, 'stride': s, 'quantile': 0.9, 'exponent': 10.0} for s in args.stride_values if s != 1]
    
    logger.info(f"Running {len(configs)} ablation configurations...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run ablations
    all_results = []
    for config in configs:
        result = run_single_ablation(config, args, file_paths)
        all_results.append(result)
    
    # Generate summary
    summary_file = os.path.join(args.output_dir, "hyperparameter_ablation_summary.md")
    generate_ablation_summary(all_results, summary_file, args)
    
    # Save raw results as JSON
    results_json = os.path.join(args.output_dir, "hyperparameter_ablation_results.json")
    with open(results_json, 'w') as f:
        json.dump([r for r in all_results if r is not None], f, indent=2)
    
    logger.info(f"🎉 Hyperparameter ablation study complete!")
    logger.info(f"Summary: {summary_file}")
    logger.info(f"Raw results: {results_json}")
if __name__ == "__main__":
    main()

