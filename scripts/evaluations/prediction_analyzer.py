import os
import h5py
import numpy as np
from collections import Counter
from scipy.stats import entropy
from PIL import Image, ImageDraw, ImageFont
import zarr
from tqdm import tqdm
import logging
import argparse
import sys
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist
import io
import base64
import umap
try:
    from openai import OpenAI, APIError
except ImportError:
    OpenAI = None
    APIError = Exception

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PATCH_DIM = 224
WINDOW_SIZE = 8
TOP_N_REGIONS_TO_PRINT = 20
NUM_REGIONS_TO_PLOT = 5

def select_non_overlapping_regions(sorted_scores, num_to_select, window_size):
    """Selects a list of regions ensuring they do not overlap."""
    selected_regions = []
    if not sorted_scores:
        return selected_regions
    
    logger.info(f"Selecting up to {num_to_select} non-overlapping regions from {len(sorted_scores)} candidates...")
    
    for score_entry in sorted_scores:
        if len(selected_regions) >= num_to_select:
            break
        
        candidate_coord = score_entry[0]
        is_overlapping = False
        for selected_entry in selected_regions:
            selected_coord = selected_entry[0]
            # Check for overlap based on window size
            if (abs(candidate_coord[0] - selected_coord[0]) < window_size and
                abs(candidate_coord[1] - selected_coord[1]) < window_size):
                is_overlapping = True
                break
        
        if not is_overlapping:
            selected_regions.append(score_entry)
            
    logger.info(f"Selected {len(selected_regions)} non-overlapping regions.")
    return selected_regions

def load_h5_data(h5_path):
    logger.info(f"Loading cellular data from H5 file: {h5_path}")
    with h5py.File(h5_path, 'r') as f:
        centroids = f['SegmentationNode/centroids'][:]
        class_ids = f['ClassificationNode/nuclei_class_id'][:]
        class_names_bytes = f['ClassificationNode/nuclei_class_name'][:]
        id_to_name_map = {i: name.decode('utf-8') for i, name in enumerate(class_names_bytes)}
    logger.info(f"Loaded {len(centroids)} nuclei across {len(id_to_name_map)} classes.")
    return centroids, class_ids, id_to_name_map

def map_nuclei_to_patches(centroids, class_ids, img_shape, patch_dim):
    logger.info(f"Mapping {len(centroids)} nuclei to patches...")
    patch_grid_rows, patch_grid_cols = img_shape[0] // patch_dim, img_shape[1] // patch_dim
    patch_to_cells = {}
    for i in tqdm(range(len(centroids)), desc="Mapping nuclei"):
        centroid_x, centroid_y = centroids[i]
        patch_row, patch_col = centroid_y // patch_dim, centroid_x // patch_dim
        patch_coord = (patch_row, patch_col)
        if patch_coord not in patch_to_cells: patch_to_cells[patch_coord] = []
        patch_to_cells[patch_coord].append(class_ids[i])
    logger.info(f"Mapped nuclei to {len(patch_to_cells)} unique patches.")
    return patch_to_cells, (patch_grid_rows, patch_grid_cols)

def calculate_median_pairwise_distance(points: np.ndarray) -> float:
    if points.shape[0] < 2: return 0.0
    distances = pdist(points, 'euclidean')
    return np.median(distances) if distances.size > 0 else 0.0

def calculate_visual_diversity(raw_embeddings, patch_coords, grid_shape, umap_dims=30, stride=1):
    logger.info(f"Calculating visual diversity using UMAP with {umap_dims} dimensions (stride={stride})...")
    visual_scores = {}

    logger.info(f"Fitting global UMAP to {umap_dims} dimensions...")
    reducer = umap.UMAP(n_components=umap_dims, random_state=42, n_neighbors=15, min_dist=0.1)
    all_reduced_embeddings = reducer.fit_transform(raw_embeddings)
    
    logger.info("Creating map from coordinates to pre-computed reduced embeddings for fast lookup...")
    coord_to_reduced_embedding = {tuple(p): emb for p, emb in zip(patch_coords, all_reduced_embeddings)}

    for r_start in tqdm(range(0, grid_shape[0] - WINDOW_SIZE + 1, stride), desc="Visual Diversity Scan"):
        for c_start in range(0, grid_shape[1] - WINDOW_SIZE + 1, stride):
            window_reduced_points = []
            for r_offset in range(WINDOW_SIZE):
                for c_offset in range(WINDOW_SIZE):
                    coord = (r_start + r_offset, c_start + c_offset)
                    if coord in coord_to_reduced_embedding:
                        window_reduced_points.append(coord_to_reduced_embedding[coord])
            
            if len(window_reduced_points) < 2:
                visual_scores[(r_start, c_start)] = 0.0
                continue

            reduced_points_np = np.array(window_reduced_points)
            score = calculate_median_pairwise_distance(reduced_points_np)
            visual_scores[(r_start, c_start)] = score
    
    return visual_scores
def create_and_save_combined_heatmap(scores, grid_shape, output_path, score_type="Combined", top_regions=None):
    """Creates and saves a heatmap of combined diversity scores, optionally highlighting top regions."""
    logger.info(f"Generating diversity heatmap for {score_type} scores...")
    heatmap = np.full(grid_shape, np.nan, dtype=float)
    
    for (r, c), score in scores:
        center_r, center_c = r + WINDOW_SIZE // 2, c + WINDOW_SIZE // 2
        if 0 <= center_r < grid_shape[0] and 0 <= center_c < grid_shape[1]:
            heatmap[center_r, center_c] = score
            
    if np.all(np.isnan(heatmap)):
        logger.warning("Heatmap is empty, skipping generation.")
        return

    # Use a non-interactive backend for Matplotlib
    plt.switch_backend('Agg')
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(heatmap, cmap='viridis', interpolation='nearest', origin='upper')

    # Add bounding boxes for top regions if provided
    if top_regions:
        for (r, c), _ in top_regions:
            rect = plt.Rectangle((c - 0.5, r - 0.5), WINDOW_SIZE, WINDOW_SIZE,
                                 linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)

    fig.colorbar(im, ax=ax, label=f'{score_type} Score', shrink=0.8)
    ax.set_title(f'Unified Diversity Heatmap ({score_type} Score)')
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")
    
    # Create a custom legend for the red box if regions were plotted
    if top_regions:
        from matplotlib.lines import Line2D
        legend_elements = [Line2D([0], [0], color='red', lw=2, label=f'Top {len(top_regions)} Regions')]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.35, 1))
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Diversity heatmap saved to: {output_path}")

def create_and_save_clean_heatmap(scores, grid_shape, output_path, cmap='viridis'):
    """Creates and saves a clean heatmap image with no axes, labels, or legends."""
    logger.info(f"Generating clean heatmap for: {output_path}")
    heatmap = np.full(grid_shape, np.nan, dtype=float)
    
    valid_scores = [item for item in scores if item is not None and len(item) == 2]
    if not valid_scores:
        logger.warning("No valid scores provided for clean heatmap, skipping.")
        return

    for (r, c), score in valid_scores:
        center_r, center_c = r + WINDOW_SIZE // 2, c + WINDOW_SIZE // 2
        if 0 <= center_r < grid_shape[0] and 0 <= center_c < grid_shape[1]:
            heatmap[center_r, center_c] = score
            
    if np.all(np.isnan(heatmap)):
        logger.warning("Heatmap is empty, skipping clean heatmap generation.")
        return

    plt.switch_backend('Agg')
    fig, ax = plt.subplots(figsize=(grid_shape[1] / 10, grid_shape[0] / 10))
    ax.imshow(heatmap, cmap=cmap, interpolation='nearest', origin='upper')
    ax.axis('off')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close(fig)
    logger.info(f"Clean heatmap saved to: {output_path}")

def stitch_and_save_image(coord, rank, prefix, score, patch_zarr, out_dir):
    """Stitches and saves an image for a given region."""
    canvas = np.full((WINDOW_SIZE * PATCH_DIM, WINDOW_SIZE * PATCH_DIM, 3), 200, dtype=np.uint8)
    for r_offset in range(WINDOW_SIZE):
        for c_offset in range(WINDOW_SIZE):
            patch_coord = (coord[0] + r_offset, coord[1] + c_offset)
            try:
                patch_data = patch_zarr[patch_coord[0], patch_coord[1]]
                r_pos, c_pos = r_offset * PATCH_DIM, c_offset * PATCH_DIM
                canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = patch_data
            except IndexError: continue
    img = Image.fromarray(canvas)
    filename = f"{prefix}_rank_{rank}_coord_{coord[0]}_{coord[1]}_score_{score:.4f}.png"
    output_path = os.path.join(out_dir, filename)
    img.save(output_path)
    return output_path

def analyze_predictions(args):
    """
    Main logic for the prediction analyzer, refactored to be callable from other scripts.
    """
    os.makedirs(args.output_dir, exist_ok=True)
    
    # --- 1. Load All Data ---
    centroids, class_ids, id_to_name_map = load_h5_data(args.h5_path)
    raw_embeddings = zarr.load(args.embeddings_path)
    patch_coords = zarr.load(args.coords_path)
    patch_tile_store = zarr.open(args.patch_tiles_zarr, mode='r')
    grid_shape = (patch_tile_store.shape[0], patch_tile_store.shape[1])
    
    # --- 2. Map Nuclei to Patches ---
    patch_to_cells, _ = map_nuclei_to_patches(centroids, class_ids, (grid_shape[0]*PATCH_DIM, grid_shape[1]*PATCH_DIM), PATCH_DIM)
    
    # --- STAGE 1: CALCULATE ALL FOUR SCORE COMPONENTS FOR ALL WINDOWS ---
    logger.info("--- Stage 1: Calculating all score components for all windows ---")

    # Component 1: Visual Diversity Score (UMAP Median Pairwise Distance)
    stride = getattr(args, 'stride', 1)  # Default to 1 for backward compatibility
    umap_dims = getattr(args, 'umap_dims', 30)  # Default to 30 for backward compatibility
    window_visual_scores = calculate_visual_diversity(raw_embeddings, patch_coords, grid_shape, umap_dims=umap_dims, stride=stride)
    
    # Component 2: Cellular Diversity Score (Entropy)
    logger.info(f"Calculating Cellular Diversity scores (stride={stride})...")
    window_cellular_scores = {}
    for r_start in range(0, grid_shape[0] - WINDOW_SIZE + 1, stride):
        for c_start in range(0, grid_shape[1] - WINDOW_SIZE + 1, stride):
            window_counts = Counter()
            total_cells = 0
            for r_offset in range(WINDOW_SIZE):
                for c_offset in range(WINDOW_SIZE):
                    patch_coord = (r_start + r_offset, c_start + c_offset)
                    if patch_coord in patch_to_cells:
                        cells = patch_to_cells[patch_coord]
                        window_counts.update(cells)
                        total_cells += len(cells)
            if total_cells > 10:
                probs = np.array(list(window_counts.values())) / total_cells
                entropy_score = entropy(probs, base=2)
                window_cellular_scores[(r_start, c_start)] = entropy_score * np.log1p(total_cells)
            else:
                window_cellular_scores[(r_start, c_start)] = 0.0

    # Component 3: Text-Embedding Conditional Score
    logger.info("Calculating Text-Embedding Conditional scores...")

    # Initialize the dictionary outside the conditional block to prevent UnboundLocalError
    window_text_conditional_scores = {}

    # Skip text-related calculations if text_embedding_path is not provided and text_weight is 0.
    if args.text_embedding_path is None or args.text_weight == 0.0:
        logger.info("Skipping text-embedding conditional score calculation (no path or text_weight is 0).")
        # Populate with zeros if not calculated
        for r_start in range(grid_shape[0] - WINDOW_SIZE + 1):
            for c_start in range(grid_shape[1] - WINDOW_SIZE + 1):
                window_text_conditional_scores[(r_start, c_start)] = 0.0
    else:
        if args.use_gpu:
            try:
                import torch
                logger.info("Using PyTorch for GPU-accelerated cosine similarity.")
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                logger.info(f"Using device: {device}")
                
                text_embedding = torch.from_numpy(np.load(args.text_embedding_path)).to(device)
                raw_embeddings_torch = torch.from_numpy(raw_embeddings).to(device)
                
                norm_raw_embeddings = torch.nn.functional.normalize(raw_embeddings_torch, p=2, dim=1)
                norm_text_embedding = torch.nn.functional.normalize(text_embedding, p=2, dim=1)
                
                cosine_similarities = torch.matmul(norm_raw_embeddings, norm_text_embedding.T).cpu().numpy()

            except ImportError:
                logger.error("PyTorch not found. Please install it (`pip install torch`) to use the GPU. Falling back to NumPy.")
                args.use_gpu = False # Fallback
        
        if not args.use_gpu:
            logger.info("Using NumPy for CPU-based cosine similarity.")
            text_embedding = np.load(args.text_embedding_path)
            norm_raw_embeddings = raw_embeddings / np.linalg.norm(raw_embeddings, axis=1, keepdims=True)
            norm_text_embedding = text_embedding / np.linalg.norm(text_embedding)
            cosine_similarities = norm_raw_embeddings @ norm_text_embedding.T

        coord_to_text_score = {tuple(p): s for p, s in zip(patch_coords, cosine_similarities.flatten())}
        
        window_text_conditional_scores = {}
        for r_start in range(0, grid_shape[0] - WINDOW_SIZE + 1, stride):
            for c_start in range(0, grid_shape[1] - WINDOW_SIZE + 1, stride):
                scores = [coord_to_text_score.get((r_start + r, c_start + c), 0.0) for r in range(WINDOW_SIZE) for c in range(WINDOW_SIZE)]
                
                if not any(s is not None for s in scores):
                    window_text_conditional_scores[(r_start, c_start)] = 0.0
                    continue

                scores = [s for s in scores if s is not None]
                if args.text_score_agg_method == 'mean':
                    window_text_conditional_scores[(r_start, c_start)] = np.mean(scores)
                elif args.text_score_agg_method == 'max':
                    window_text_conditional_scores[(r_start, c_start)] = np.max(scores)
                elif args.text_score_agg_method == 'quantile':
                    window_text_conditional_scores[(r_start, c_start)] = np.quantile(scores, args.text_score_agg_quantile)
                elif args.text_score_agg_method == 'sum_top_k':
                    top_k_scores = sorted(scores, reverse=True)[:args.text_score_top_k]
                    window_text_conditional_scores[(r_start, c_start)] = np.sum(top_k_scores)
        
        if args.text_score_exponent != 1.0:
            for coord, score in window_text_conditional_scores.items():
                window_text_conditional_scores[coord] = score ** args.text_score_exponent

    # Component 4: Cellular 'Tumor' Score (Cell Counts) - Note: This component remains specific to tumor for now.
    logger.info("Calculating Cellular 'Tumor' scores...")
    window_cellular_tumor_scores = {}
    tumor_cell_id = next((_id for _id, name in id_to_name_map.items() if "tumor" in name.lower()), None)
    if tumor_cell_id is None:
        logger.warning("Could not find a 'tumor' class in the H5 file. Cellular tumor scores will be zero.")

    for r_start in range(0, grid_shape[0] - WINDOW_SIZE + 1, stride):
        for c_start in range(0, grid_shape[1] - WINDOW_SIZE + 1, stride):
            tumor_cell_count = 0
            if tumor_cell_id is not None:
                for r_offset in range(WINDOW_SIZE):
                    for c_offset in range(WINDOW_SIZE):
                        coord = (r_start + r_offset, c_start + c_offset)
                        if coord in patch_to_cells:
                            tumor_cell_count += patch_to_cells[coord].count(tumor_cell_id)
            window_cellular_tumor_scores[(r_start, c_start)] = np.log1p(tumor_cell_count)

    # --- STAGE 2: NORMALIZE AND COMBINE SCORES FOR EACH CRITERION ---
    logger.info("--- Stage 2: Normalizing and Combining Scores ---")
    
    def normalize_scores(scores_dict):
        scores = np.array(list(scores_dict.values()))
        min_val, max_val = scores.min(), scores.max()
        if max_val == min_val: return {c: 0.5 for c in scores_dict.keys()}
        return {c: (s - min_val) / (max_val - min_val) for c, s in scores_dict.items()}

    norm_visual_diversity = normalize_scores(window_visual_scores)
    norm_cellular_diversity = normalize_scores(window_cellular_scores)
    norm_text_conditional = normalize_scores(window_text_conditional_scores)
    norm_cellular_tumor = normalize_scores(window_cellular_tumor_scores)
    
    # Combine scores for Cell Diversity ranking
    final_diversity_scores = {
        c: args.diversity_visual_weight * norm_visual_diversity.get(c, 0) + (1 - args.diversity_visual_weight) * norm_cellular_diversity.get(c, 0)
        for c in window_visual_scores.keys()
    }
    
    # Combine scores for Conditional Intensity ranking
    final_conditional_scores = {
        c: args.text_weight * norm_text_conditional.get(c, 0) + (1 - args.text_weight) * norm_cellular_tumor.get(c, 0)
        for c in window_text_conditional_scores.keys()
    }

    # --- STAGE 3: GENERATE OUTPUTS FOR EACH CRITERION ---
    logger.info("--- Stage 3: Generating All Outputs ---")

    # --- Cell Diversity Outputs ---
    diversity_output_dir = os.path.join(args.output_dir, "ranked_by_cell_diversity")
    os.makedirs(diversity_output_dir, exist_ok=True)
    ranked_diversity = sorted(final_diversity_scores.items(), key=lambda item: item[1], reverse=True)
    top_diversity_regions = select_non_overlapping_regions(ranked_diversity, NUM_REGIONS_TO_PLOT, WINDOW_SIZE)
    
    heatmap_path = os.path.join(diversity_output_dir, "heatmap_combined_diversity.png")
    create_and_save_combined_heatmap(ranked_diversity, grid_shape, heatmap_path, "Combined Diversity Score", top_diversity_regions)
    
    clean_heatmap_path = os.path.join(diversity_output_dir, "heatmap_combined_diversity_clean.png")
    create_and_save_clean_heatmap(ranked_diversity, grid_shape, clean_heatmap_path, cmap='viridis')
    
    with open(os.path.join(diversity_output_dir, "ranking.txt"), 'w') as f:
        f.write(f"Ranking by Combined Diversity Score (Visual Weight: {args.diversity_visual_weight})\n")
        for i, (coord, score) in enumerate(ranked_diversity):
            f.write(f"Rank {i+1}. Coord: {coord}, Score: {score:.4f}\n")
            f.write(f"  - Norm Visual: {norm_visual_diversity.get(coord, 0):.3f}, Norm Cellular: {norm_cellular_diversity.get(coord, 0):.3f}\n")
    for i, (coord, score) in enumerate(top_diversity_regions):
        stitch_and_save_image(coord, i+1, "top_diversity", score, patch_tile_store, diversity_output_dir)

    # --- Conditional Intensity Outputs ---
    conditional_output_dir = os.path.join(args.output_dir, "ranked_by_conditional_intensity")
    os.makedirs(conditional_output_dir, exist_ok=True)
    ranked_conditional = sorted(final_conditional_scores.items(), key=lambda item: item[1], reverse=True)
    top_conditional_regions = select_non_overlapping_regions(ranked_conditional, NUM_REGIONS_TO_PLOT, WINDOW_SIZE)

    heatmap_path = os.path.join(conditional_output_dir, "heatmap_combined_conditional.png")
    create_and_save_combined_heatmap(ranked_conditional, grid_shape, heatmap_path, "Combined Conditional Score", top_conditional_regions)

    clean_heatmap_path = os.path.join(conditional_output_dir, "heatmap_combined_conditional_clean.png")
    create_and_save_clean_heatmap(ranked_conditional, grid_shape, clean_heatmap_path, cmap='viridis')

    with open(os.path.join(conditional_output_dir, "ranking.txt"), 'w') as f:
        f.write(f"Ranking by Combined Conditional Score (Text Weight: {args.text_weight})\n")
        for i, (coord, score) in enumerate(ranked_conditional):
            f.write(f"Rank {i+1}. Coord: {coord}, Score: {score:.4f}\n")
            f.write(f"  - Norm Text: {norm_text_conditional.get(coord, 0):.3f}, Norm Cellular: {norm_cellular_tumor.get(coord, 0):.3f}\n")
    for i, (coord, score) in enumerate(top_conditional_regions):
        stitch_and_save_image(coord, i+1, "top_conditional", score, patch_tile_store, conditional_output_dir)
    logger.info("Analysis complete. Outputs are saved in the specified directory.")

def main():
    parser = argparse.ArgumentParser(description="Generate weighted rankings for cell diversity and conditional intensity.")
    # Inputs
    parser.add_argument("--h5_path", required=True, help="Path to HDF5 cell annotations.")
    parser.add_argument("--embeddings_path", required=True, help="Path to Zarr patch embeddings.")
    parser.add_argument("--coords_path", required=True, help="Path to Zarr embedding coordinates.")
    parser.add_argument("--patch_tiles_zarr", required=True, help="Path to Zarr patch tiles for visualization.")
    parser.add_argument("--output_dir", required=True, help="Directory to save all analysis results.")
    parser.add_argument("--text_embedding_path", required=False, help="Path to the text embedding file (.npy) for conditional scoring. Required unless text_weight is 0.")
    
    # Weighting parameters
    parser.add_argument("--diversity_visual_weight", type=float, default=0.5, help="Weight for the visual (embedding) component of the diversity score [0.0-1.0].")
    parser.add_argument("--text_weight", type=float, default=0.5, help="Weight for the text embedding component of the conditional score [0.0-1.0].")

    # Parameters for text embedding scoring
    parser.add_argument("--text_score_agg_method", type=str, default="quantile", choices=["mean", "max", "quantile", "sum_top_k"], help="Aggregation method for text-based scoring in a window.")
    parser.add_argument("--text_score_agg_quantile", type=float, default=0.9, help="Quantile to use if --text_score_agg_method is 'quantile'.")
    parser.add_argument("--text_score_top_k", type=int, default=5, help="The number of top patches to sum if --text_score_agg_method is 'sum_top_k'.")
    parser.add_argument("--text_score_exponent", type=float, default=10.0, help="Apply a power transformation to the text scores to enhance contrast.")
    parser.add_argument("--use_gpu", action='store_true', help="If set, uses torch for GPU-accelerated cosine similarity.")
    
    # Hyperparameters for ablation studies (Reviewer 1 response)
    parser.add_argument("--stride", type=int, default=1, help="Stride for the sliding window (default=1). Use 2 or 4 for faster computation with reduced overlap.")
    parser.add_argument("--umap_dims", type=int, default=30, help="Number of UMAP dimensions for visual diversity calculation (default=30). Test with 10, 20, 40 for ablation.")

    args = parser.parse_args()
    analyze_predictions(args)

if __name__ == "__main__":
    main() 