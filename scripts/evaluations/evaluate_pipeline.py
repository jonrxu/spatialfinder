import argparse
import re
import numpy as np
from scipy.stats import spearmanr, ttest_ind, ttest_rel, mannwhitneyu
import logging
import os
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_ranking_file(file_path: str) -> list[tuple[int, int]]:
    """Parse ranking.txt file to extract ordered coordinates."""
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"Ranking file not found: {file_path}")

    coords = []
    # Regex to find coordinates like "Coord: (12, 34)" or "Top-Left: (12, 34)"
    coord_regex = re.compile(r"(?:Coord|Top-Left): \((\d+), (\d+)\)")
    
    with open(file_path, 'r') as f:
        for line in f:
            match = coord_regex.search(line)
            if match:
                r, c = int(match.group(1)), int(match.group(2))
                coords.append((r, c))
    
    if not coords:
        logger.warning(f"No coordinates were parsed from {file_path}. The file might be empty or in the wrong format.")

    return coords

def calculate_iou(boxA, boxB):
    """Calculate IoU of two bounding boxes."""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

def calculate_average_iou(gt_coords, pred_coords, k_values, window_size=8):
    """Calculate average IoU for top-K predictions vs ground truth."""
    logger.info("Calculating Average IoU...")
    avg_ious = {}
    for k in k_values:
        if len(gt_coords) < k or len(pred_coords) < k:
            logger.warning(f"Cannot calculate Average IoU @{k} because one or both lists have fewer than {k} items.")
            avg_ious[k] = None
            continue

        gt_boxes = [(r, c, r + window_size, c + window_size) for r, c in gt_coords[:k]]
        pred_boxes = [(r, c, r + window_size, c + window_size) for r, c in pred_coords[:k]]

        total_iou = 0
        matches = 0
        
        # Use a greedy approach to match prediction boxes to ground truth boxes
        matched_gt_indices = set()
        for pred_box in pred_boxes:
            best_iou = 0
            best_gt_idx = -1
            for i, gt_box in enumerate(gt_boxes):
                if i in matched_gt_indices:
                    continue
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i
            
            if best_gt_idx != -1:
                total_iou += best_iou
                matched_gt_indices.add(best_gt_idx)
                if best_iou > 0: # Consider it a match if there is any overlap
                    matches +=1
        
        avg_iou = total_iou / k if k > 0 else 0
        avg_ious[k] = avg_iou
        logger.info(f"Average IoU@{k}: {avg_iou:.4f} (Matches: {matches}/{k})")

    return avg_ious

def calculate_set_iou(gt_coords, pred_coords, k_values, window_size=8):
    """Calculate IoU of combined top-K region sets."""
    logger.info("Calculating Set IoU...")
    set_ious = {}
    for k in k_values:
        if len(gt_coords) < k or len(pred_coords) < k:
            logger.warning(f"Cannot calculate Set IoU @{k} because one or both lists have fewer than {k} items.")
            set_ious[k] = None
            continue

        gt_patches = set()
        for r, c in gt_coords[:k]:
            for r_offset in range(window_size):
                for c_offset in range(window_size):
                    gt_patches.add((r + r_offset, c + c_offset))

        pred_patches = set()
        for r, c in pred_coords[:k]:
            for r_offset in range(window_size):
                for c_offset in range(window_size):
                    pred_patches.add((r + r_offset, c + c_offset))
        
        intersection = len(gt_patches.intersection(pred_patches))
        union = len(gt_patches.union(pred_patches))
        
        iou = intersection / union if union > 0 else 0
        set_ious[k] = iou
        logger.info(f"Set IoU@{k}: {iou:.4f} (Intersection: {intersection}, Union: {union})")
        
    return set_ious

def calculate_spearman_correlation(gt_coords: list, pred_coords: list) -> tuple[float, float, int]:
    """Calculate Spearman's rank correlation. Returns (rho, p_value, n_common)."""
    logger.info("Calculating Spearman correlation...")
    
    # Create rank dictionaries for efficient lookup
    gt_rank_map = {coord: i for i, coord in enumerate(gt_coords)}
    pred_rank_map = {coord: i for i, coord in enumerate(pred_coords)}

    # Find the set of common coordinates
    common_coords = set(gt_rank_map.keys()) & set(pred_rank_map.keys())
    num_common = len(common_coords)

    if num_common < 2:
        logger.warning(f"Cannot calculate correlation with only {num_common} common region(s).")
        return 0.0, 1.0, num_common

    # Create lists of ranks for only the common items
    gt_ranks = [gt_rank_map[c] for c in common_coords]
    pred_ranks = [pred_rank_map[c] for c in common_coords]
    
    correlation, p_value = spearmanr(gt_ranks, pred_ranks)
    
    logger.info(f"Correlation calculated over {num_common} common regions.")
    return correlation, p_value, num_common

def calculate_top_k_overlap(gt_coords: list, pred_coords: list, k_values: list[int]) -> dict[int, float]:
    """Calculate percentage overlap in top-K items of two rankings."""
    logger.info("Calculating Top-K Overlap...")
    overlaps = {}
    for k in k_values:
        if len(gt_coords) < k or len(pred_coords) < k:
            logger.warning(f"Cannot calculate Overlap@{k} because one or both lists have fewer than {k} items.")
            overlaps[k] = None # Indicate that it could not be calculated
            continue

        gt_top_k = set(gt_coords[:k])
        pred_top_k = set(pred_coords[:k])
        
        overlap_count = len(gt_top_k.intersection(pred_top_k))
        overlap_percentage = (overlap_count / k) * 100.0
        overlaps[k] = overlap_percentage
        logger.info(f"Overlap@{k}: {overlap_count}/{k} ({overlap_percentage:.2f}%)")
        
    return overlaps

def interpret_spearman(rho: float) -> str:
    """Qualitative interpretation of Spearman's rho."""
    if rho > 0.7: return "Excellent"
    if rho > 0.5: return "Good"
    if rho > 0.3: return "Moderate"
    if rho > 0.1: return "Weak"
    return "Negligible"
def calculate_bootstrap_ci(gt_coords: list, pred_coords: list, n_bootstrap: int = 1000, ci_level: float = 0.95) -> dict:
    """Calculate bootstrap confidence intervals for Spearman correlation."""
    logger.info(f"Calculating {int(ci_level*100)}% CI (n={n_bootstrap})...")
    
    # Create rank dictionaries
    gt_rank_map = {coord: i for i, coord in enumerate(gt_coords)}
    pred_rank_map = {coord: i for i, coord in enumerate(pred_coords)}
    
    # Find common coordinates
    common_coords = list(set(gt_rank_map.keys()) & set(pred_rank_map.keys()))
    n = len(common_coords)
    
    if n < 10:
        logger.warning(f"Insufficient common items ({n}) for bootstrap CI.")
        return {'error': f'Insufficient common items ({n}) for bootstrap CI'}
    
    # Get ranks for common items
    gt_ranks = np.array([gt_rank_map[c] for c in common_coords])
    pred_ranks = np.array([pred_rank_map[c] for c in common_coords])
    
    # Bootstrap for Spearman correlation
    bootstrap_rhos = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        rho, _ = spearmanr(gt_ranks[indices], pred_ranks[indices])
        bootstrap_rhos.append(rho)
    
    bootstrap_rhos = np.array(bootstrap_rhos)
    alpha = 1 - ci_level
    rho_ci_lower = np.percentile(bootstrap_rhos, 100 * alpha / 2)
    rho_ci_upper = np.percentile(bootstrap_rhos, 100 * (1 - alpha / 2))
    
    results = {
        'spearman_rho_ci': {
            'lower': float(rho_ci_lower),
            'upper': float(rho_ci_upper),
            'ci_level': ci_level,
            'n_bootstrap': n_bootstrap
        }
    }
    
    logger.info(f"Spearman ρ {int(ci_level*100)}% CI: [{rho_ci_lower:.4f}, {rho_ci_upper:.4f}]")
    
    return results
def calculate_statistical_tests(gt_coords: list, pred_coords: list, k_values: list[int]) -> dict:
    """Calculate statistical significance tests (t-test, Mann-Whitney, permutation)."""
    logger.info("Running statistical tests...")
    results = {}
    
    # 1. Create rank dictionaries
    gt_rank_map = {coord: i for i, coord in enumerate(gt_coords)}
    pred_rank_map = {coord: i for i, coord in enumerate(pred_coords)}
    
    # Find common coordinates
    common_coords = list(set(gt_rank_map.keys()) & set(pred_rank_map.keys()))
    num_common = len(common_coords)
    
    if num_common < 3:
        logger.warning(f"Insufficient common items ({num_common}) for statistical tests.")
        return {'error': f'Insufficient common items ({num_common}) for statistical tests'}
    
    # Get ranks for common items
    gt_ranks = np.array([gt_rank_map[c] for c in common_coords])
    pred_ranks = np.array([pred_rank_map[c] for c in common_coords])
    
    # 2. Paired t-test on rank positions
    # Tests if there's a significant difference in how items are ranked
    t_stat_paired, p_paired = ttest_rel(gt_ranks, pred_ranks)
    results['paired_ttest'] = {
        't_statistic': float(t_stat_paired),
        'p_value': float(p_paired),
        'significant_at_0.05': bool(p_paired < 0.05),
        'interpretation': 'Rankings significantly different' if p_paired < 0.05 else 'No significant difference in rankings'
    }
    logger.info(f"Paired t-test: t={t_stat_paired:.4f}, p={p_paired:.4g}")
    
    # 3. Mann-Whitney U test (non-parametric alternative)
    u_stat, p_mannwhitney = mannwhitneyu(gt_ranks, pred_ranks, alternative='two-sided')
    results['mann_whitney_u'] = {
        'u_statistic': float(u_stat),
        'p_value': float(p_mannwhitney),
        'significant_at_0.05': bool(p_mannwhitney < 0.05)
    }
    logger.info(f"Mann-Whitney U test: U={u_stat:.4f}, p={p_mannwhitney:.4g}")
    
    # 4. Permutation test for Top-K overlap significance
    # Tests if the observed overlap is significantly better than random
    results['overlap_significance'] = {}
    n_permutations = 1000
    
    for k in k_values:
        if len(gt_coords) < k or len(pred_coords) < k:
            continue
        
        gt_top_k = set(gt_coords[:k])
        pred_top_k = set(pred_coords[:k])
        observed_overlap = len(gt_top_k.intersection(pred_top_k))
        
        # Generate null distribution by random permutation
        null_overlaps = []
        all_coords = list(set(gt_coords) | set(pred_coords))
        
        for _ in range(n_permutations):
            random_pred = np.random.choice(len(all_coords), size=k, replace=False)
            random_top_k = set(all_coords[i] for i in random_pred)
            null_overlaps.append(len(gt_top_k.intersection(random_top_k)))
        
        null_overlaps = np.array(null_overlaps)
        # One-sided p-value: probability of observing this overlap or better by chance
        p_permutation = (np.sum(null_overlaps >= observed_overlap) + 1) / (n_permutations + 1)
        
        results['overlap_significance'][str(k)] = {
            'observed_overlap': int(observed_overlap),
            'expected_by_chance': float(np.mean(null_overlaps)),
            'p_value': float(p_permutation),
            'significant_at_0.05': bool(p_permutation < 0.05),
            'interpretation': f'Overlap significantly better than random (p={p_permutation:.4g})' if p_permutation < 0.05 else 'Overlap not significantly better than random'
        }
        logger.info(f"Overlap@{k} significance: observed={observed_overlap}, expected={np.mean(null_overlaps):.1f}, p={p_permutation:.4g}")
    
    return results
def main():
    parser = argparse.ArgumentParser(description="Evaluate a prediction ranking against a ground truth ranking.")
    parser.add_argument("--ground_truth_ranking", required=True, help="Path to the ground truth ranking.txt file.")
    parser.add_argument("--prediction_ranking", required=True, help="Path to the prediction pipeline's ranking.txt file.")
    parser.add_argument("--output_file", required=True, help="Path to save the evaluation results as a JSON file.")
    parser.add_argument("--window_size", type=int, default=8, help="Window size for a patch to calculate IoU metrics. If 0, IoU is skipped.")
    args = parser.parse_args()

    try:
        # --- 1. Load and Parse Data ---
        logger.info("--- Step 1: Loading and Parsing Ranking Files ---")
        gt_coords = parse_ranking_file(args.ground_truth_ranking)
        pred_coords = parse_ranking_file(args.prediction_ranking)
        
        if not gt_coords or not pred_coords:
            logger.error("One or both ranking files are empty or could not be parsed. Aborting evaluation.")
            # Create a dummy JSON to prevent downstream failures
            os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
            with open(args.output_file, 'w') as f:
                json.dump({'error': 'Input ranking file(s) were empty or invalid.'}, f)
            return

        total_windows = len(gt_coords)
        logger.info(f"Total windows: {total_windows}")

        k_val_10_percent = int(total_windows * 0.1)
        k_values = sorted(list(set([10, 50, 100, 500, 1000, k_val_10_percent])))
        logger.info(f"Using K values for analysis: {k_values} (includes 10% of {total_windows} which is {k_val_10_percent})")

        # --- 2. Perform Evaluations ---
        logger.info("--- Step 2: Performing Evaluations ---")
        spearman_rho, spearman_p, common_items = calculate_spearman_correlation(gt_coords, pred_coords)
        top_k_overlaps = calculate_top_k_overlap(gt_coords, pred_coords, k_values)
        
        avg_ious = None
        set_ious = None
        if args.window_size > 0:
            avg_ious = calculate_average_iou(gt_coords, pred_coords, k_values, args.window_size)
            set_ious = calculate_set_iou(gt_coords, pred_coords, k_values, args.window_size)
        
        # Calculate statistical significance tests (Reviewer 1 Comment 3)
        statistical_tests = calculate_statistical_tests(gt_coords, pred_coords, k_values)
        
        # Calculate bootstrap confidence intervals (Reviewer 1 Comment 3)
        bootstrap_ci = calculate_bootstrap_ci(gt_coords, pred_coords, n_bootstrap=1000, ci_level=0.95)

        # --- 3. Generate and Display Report ---
        logger.info("--- Step 3: Generating Final Report ---")
        
        report_str = []
        report_str.append("="*60)
        report_str.append("PIPELINE EVALUATION REPORT")
        report_str.append("="*60)
        report_str.append(f"Ground Truth: {os.path.basename(os.path.dirname(args.ground_truth_ranking))}")
        report_str.append(f"Prediction:   {os.path.basename(os.path.dirname(args.prediction_ranking))}")
        report_str.append("-"*60)
        
        report_str.append("\n[ Spearman's Rank Correlation ]")
        report_str.append(f"Correlation (rho): {spearman_rho:.4f}")
        if bootstrap_ci and 'spearman_rho_ci' in bootstrap_ci:
            ci = bootstrap_ci['spearman_rho_ci']
            report_str.append(f"95% CI: [{ci['lower']:.4f}, {ci['upper']:.4f}]")
        report_str.append(f"p-value: {spearman_p:.4g}")
        report_str.append(f"Compared over {common_items} common regions.")
        report_str.append(f"Interpretation: {interpret_spearman(spearman_rho)}")
        report_str.append("-"*60)
        
        report_str.append("\n[ Top-K Overlap Analysis (Exact Match) ]")
        report_str.append("Measures how many of the predicted top regions are also in the ground truth top regions.")
        for k, overlap in sorted(top_k_overlaps.items()):
            if overlap is not None:
                report_str.append(f"  - Overlap@{k}: {overlap:.2f}%")
            else:
                report_str.append(f"  - Overlap@{k}: Not calculated (insufficient data).")
        report_str.append("="*60)

        if avg_ious:
            report_str.append("\n[ Average IoU for Top-K Regions ]")
            report_str.append("Measures the average physical overlap of predicted top regions with ground truth top regions.")
            for k, avg_iou in sorted(avg_ious.items()):
                if avg_iou is not None:
                    report_str.append(f"  - Average IoU@{k}: {avg_iou:.4f}")
                else:
                    report_str.append(f"  - Average IoU@{k}: Not calculated (insufficient data).")
            report_str.append("-"*60)

        if set_ious:
            report_str.append("\n[ Set IoU for Top-K Regions ]")
            report_str.append("Measures the IoU of the combined area of all top-K regions.")
            for k, set_iou in sorted(set_ious.items()):
                if set_iou is not None:
                    report_str.append(f"  - Set IoU@{k}: {set_iou:.4f}")
                else:
                    report_str.append(f"  - Set IoU@{k}: Not calculated (insufficient data).")
            report_str.append("-"*60)
        
        # Statistical Significance Tests (Reviewer 1 Comment 3)
        if statistical_tests and 'error' not in statistical_tests:
            report_str.append("\n[ Statistical Significance Tests ]")
            report_str.append("Two-sided tests comparing predicted and ground truth rankings.")
            
            if 'paired_ttest' in statistical_tests:
                tt = statistical_tests['paired_ttest']
                report_str.append(f"\n  Paired t-test (rank positions):")
                report_str.append(f"    - t-statistic: {tt['t_statistic']:.4f}")
                report_str.append(f"    - p-value: {tt['p_value']:.4g}")
                report_str.append(f"    - Significant at α=0.05: {'Yes' if tt['significant_at_0.05'] else 'No'}")
            
            if 'mann_whitney_u' in statistical_tests:
                mw = statistical_tests['mann_whitney_u']
                report_str.append(f"\n  Mann-Whitney U test (non-parametric):")
                report_str.append(f"    - U-statistic: {mw['u_statistic']:.4f}")
                report_str.append(f"    - p-value: {mw['p_value']:.4g}")
                report_str.append(f"    - Significant at α=0.05: {'Yes' if mw['significant_at_0.05'] else 'No'}")
            
            if 'overlap_significance' in statistical_tests:
                report_str.append(f"\n  Overlap Significance (permutation test, n=1000):")
                for k_str, sig_data in sorted(statistical_tests['overlap_significance'].items(), key=lambda x: int(x[0])):
                    report_str.append(f"    - Overlap@{k_str}: observed={sig_data['observed_overlap']}, " 
                                     f"expected={sig_data['expected_by_chance']:.1f}, p={sig_data['p_value']:.4g}"
                                     f" {'*' if sig_data['significant_at_0.05'] else ''}")
            
            report_str.append("="*60)

        final_report = "\n".join(report_str)
        print(final_report)

        # --- 4. Save Results to File ---
        output_dir = os.path.dirname(args.output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        logger.info(f"Saving results to {args.output_file}")
        spearman_result = {
            'rho': spearman_rho,
            'p_value': spearman_p,
            'common_items': common_items,
            'interpretation': interpret_spearman(spearman_rho)
        }
        # Add confidence intervals to Spearman result
        if bootstrap_ci and 'spearman_rho_ci' in bootstrap_ci:
            spearman_result['ci_95_lower'] = bootstrap_ci['spearman_rho_ci']['lower']
            spearman_result['ci_95_upper'] = bootstrap_ci['spearman_rho_ci']['upper']
        
        results = {
            'spearman_correlation': spearman_result,
            'top_k_overlap': top_k_overlaps
        }

        if avg_ious and set_ious:
            # For backward compatibility, check if the keys exist
            if 'average_iou_top_k' not in results:
                results['average_iou_top_k'] = {}
            if 'set_iou_top_k' not in results:
                results['set_iou_top_k'] = {}

            results['average_iou_top_k'].update({str(k): v for k, v in avg_ious.items()})
            results['set_iou_top_k'].update({str(k): v for k, v in set_ious.items()})
        
        # Add statistical tests to results (Reviewer 1 Comment 3)
        if statistical_tests and 'error' not in statistical_tests:
            results['statistical_tests'] = statistical_tests

        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=4)
        
        logger.info("Evaluation complete.")

    except FileNotFoundError as e:
        logger.error(e)
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    main() 