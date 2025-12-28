"""Random baseline evaluation: generates random ROI rankings for comparison."""

import argparse
import os
import sys
import json
import numpy as np
import subprocess
import logging
from pathlib import Path
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_ranking_file(file_path: str) -> list[tuple[int, int]]:
    """Parse a ranking.txt file to extract coordinates."""
    import re
    coords = []
    coord_regex = re.compile(r"(?:Coord|Top-Left): \((\d+), (\d+)\)")
    
    with open(file_path, 'r') as f:
        for line in f:
            match = coord_regex.search(line)
            if match:
                r, c = int(match.group(1)), int(match.group(2))
                coords.append((r, c))
    return coords
def generate_random_ranking(coords: list, seed: int, output_path: str):
    """Shuffle coordinates randomly and save as a ranking file."""
    rng = np.random.default_rng(seed)
    shuffled = coords.copy()
    rng.shuffle(shuffled)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(f"Random Ranking (seed={seed})\n")
        for i, (r, c) in enumerate(shuffled, 1):
            f.write(f"Rank {i}. Coord: ({r}, {c}), Score: {1.0 - i/len(shuffled):.4f}\n")
    
    return output_path
def run_evaluation(gt_path: str, pred_path: str, output_json: str) -> dict:
    """Run the evaluation pipeline and return results."""
    eval_cmd = [
        sys.executable, 'scripts/evaluations/evaluate_pipeline.py',
        '--ground_truth_ranking', gt_path,
        '--prediction_ranking', pred_path,
        '--output_file', output_json
    ]
    
    try:
        subprocess.run(eval_cmd, check=True, capture_output=True, text=True)
        with open(output_json, 'r') as f:
            return json.load(f)
    except subprocess.CalledProcessError as e:
        logger.error(f"Evaluation failed: {e.stderr}")
        return None
def aggregate_results(all_results: list[dict]) -> dict:
    """Aggregate results across multiple random seeds."""
    if not all_results:
        return {}
    
    # Get all keys from first result
    keys_to_aggregate = ['spearman_rho']
    
    aggregated = {}
    
    # Spearman's rho
    rhos = [r.get('spearman_rho', 0) for r in all_results if r]
    if rhos:
        aggregated['spearman_rho_mean'] = np.mean(rhos)
        aggregated['spearman_rho_std'] = np.std(rhos)
        aggregated['spearman_rho_values'] = rhos
    
    # Top-K overlap (use first available k)
    if all_results[0] and 'top_k_overlap' in all_results[0]:
        for k in all_results[0]['top_k_overlap'].keys():
            overlaps = [r['top_k_overlap'].get(k, 0) for r in all_results if r and 'top_k_overlap' in r]
            if overlaps:
                aggregated[f'overlap_{k}_mean'] = np.mean(overlaps)
                aggregated[f'overlap_{k}_std'] = np.std(overlaps)
    
    # Set IoU
    if all_results[0] and 'set_iou_top_k' in all_results[0]:
        for k in all_results[0]['set_iou_top_k'].keys():
            ious = [r['set_iou_top_k'].get(k, 0) for r in all_results if r and 'set_iou_top_k' in r]
            if ious:
                aggregated[f'iou_{k}_mean'] = np.mean(ious)
                aggregated[f'iou_{k}_std'] = np.std(ious)
    
    return aggregated
def main():
    parser = argparse.ArgumentParser(description="Generate and evaluate random ROI selection baseline.")
    parser.add_argument("--eval_base_dir", required=True, help="Base evaluation directory (e.g., data/evaluations/prostate)")
    parser.add_argument("--tissue_name", required=True, help="Tissue name (e.g., prostate)")
    parser.add_argument("--n_seeds", type=int, default=10, help="Number of random seeds to average over")
    parser.add_argument("--output_dir", default=None, help="Output directory for random baseline results")
    parser.add_argument("--skip_tumor", action='store_true', help="Skip tumor benchmark (for non-cancerous tissues like kidney)")
    
    args = parser.parse_args()
    
    # Setup paths
    if args.output_dir is None:
        args.output_dir = os.path.join(args.eval_base_dir, "random_baseline")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find ground truth files
    gt_base = os.path.join(args.eval_base_dir, f"{args.tissue_name}_ground_truth")
    
    benchmarks = {}
    
    # Diversity benchmark - try multiple possible paths
    diversity_paths = [
        os.path.join(gt_base, "gene_derived_diversity", "gene_derived_ranking.txt"),
        os.path.join(gt_base, "gene_based_diversity", "ranked_by_cellular_diversity", "ranking.txt"),
    ]
    for diversity_gt in diversity_paths:
        if os.path.exists(diversity_gt):
            benchmarks['diversity'] = diversity_gt
            logger.info(f"Found diversity GT: {diversity_gt}")
            break
    else:
        logger.warning(f"Diversity GT not found in any of: {diversity_paths}")
    
    # Tumor benchmark
    if not args.skip_tumor:
        tumor_gt = os.path.join(gt_base, "gene_based_tumor", "ranked_by_tumor_cell_count", "ranking.txt")
        if os.path.exists(tumor_gt):
            benchmarks['tumor'] = tumor_gt
            logger.info(f"Found tumor GT: {tumor_gt}")
        else:
            logger.warning(f"Tumor GT not found: {tumor_gt}")
    
    if not benchmarks:
        logger.error("No ground truth files found!")
        sys.exit(1)
    
    all_results = {}
    
    for benchmark_name, gt_path in benchmarks.items():
        logger.info(f"=== Processing {benchmark_name} benchmark ===")
        
        # Parse ground truth to get all coordinates
        gt_coords = parse_ranking_file(gt_path)
        logger.info(f"Found {len(gt_coords)} coordinates in ground truth")
        
        # Run evaluation for each seed
        seed_results = []
        for seed in range(args.n_seeds):
            logger.info(f"Running seed {seed + 1}/{args.n_seeds}...")
            
            # Generate random ranking
            random_ranking_path = os.path.join(args.output_dir, benchmark_name, f"random_seed_{seed}", "ranking.txt")
            generate_random_ranking(gt_coords, seed=seed, output_path=random_ranking_path)
            
            # Evaluate
            eval_output = os.path.join(args.output_dir, benchmark_name, f"random_seed_{seed}", "evaluation.json")
            result = run_evaluation(gt_path, random_ranking_path, eval_output)
            if result:
                seed_results.append(result)
        
        # Aggregate results
        aggregated = aggregate_results(seed_results)
        all_results[benchmark_name] = aggregated
        
        # Print summary
        logger.info(f"\n=== {benchmark_name.upper()} Random Baseline (n={len(seed_results)} seeds) ===")
        if 'spearman_rho_mean' in aggregated:
            logger.info(f"Spearman's ρ: {aggregated['spearman_rho_mean']:.4f} ± {aggregated['spearman_rho_std']:.4f}")
        
        # Find Overlap@10% key
        for key in aggregated:
            if 'overlap' in key and '10%' in key or (key.startswith('overlap_') and 'mean' in key):
                k_name = key.replace('_mean', '')
                if f'{k_name}_std' in aggregated:
                    logger.info(f"{k_name}: {aggregated[key]:.2f}% ± {aggregated[f'{k_name}_std']:.2f}%")
    
    # Save aggregated results
    output_json = os.path.join(args.output_dir, "random_baseline_summary.json")
    with open(output_json, 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nResults saved to: {output_json}")
    
    # Generate markdown summary
    summary_md = os.path.join(args.output_dir, "random_baseline_summary.md")
    with open(summary_md, 'w') as f:
        f.write(f"# Random Baseline Results for {args.tissue_name.title()}\n\n")
        f.write(f"Averaged over {args.n_seeds} random seeds.\n\n")
        
        for benchmark_name, results in all_results.items():
            f.write(f"## {benchmark_name.title()} Benchmark\n\n")
            if 'spearman_rho_mean' in results:
                f.write(f"- **Spearman's ρ**: {results['spearman_rho_mean']:.4f} ± {results['spearman_rho_std']:.4f}\n")
            
            # Find key metrics
            for k_suffix in ['10%', '50', '100']:
                for metric in ['overlap', 'iou']:
                    mean_key = f'{metric}_{k_suffix}_mean'
                    std_key = f'{metric}_{k_suffix}_std'
                    if mean_key in results:
                        if metric == 'overlap':
                            f.write(f"- **Overlap@{k_suffix}**: {results[mean_key]:.2f}% ± {results[std_key]:.2f}%\n")
                        else:
                            f.write(f"- **IoU@{k_suffix}**: {results[mean_key]:.4f} ± {results[std_key]:.4f}\n")
            f.write("\n")
    
    logger.info(f"Summary saved to: {summary_md}")
if __name__ == "__main__":
    main()

