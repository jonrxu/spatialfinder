import os
import numpy as np
import zarr
from umap import UMAP
from scipy.spatial import ConvexHull
from scipy.stats import entropy
from tqdm import tqdm
import logging
import matplotlib.pyplot as plt
from PIL import Image
import argparse
import sys
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
WINDOW_SIZE_R = 8
WINDOW_SIZE_C = 8
MIN_PATCHES_FOR_CONVEX_HULL = 3
TOP_N_REGIONS_TO_PRINT = 20
NUM_REGIONS_TO_PLOT = 5
PATCH_DIM = 224
PIXEL_STD_DEV_THRESHOLD_INFORMATIVE = 10.0

# Determine project root based on script location
try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_script_dir, ".."))
except NameError:
    project_root = os.path.abspath(os.getcwd())
    logger.warning(f"__file__ not defined, assuming project root is current working directory: {project_root}")
    if os.path.basename(project_root) == "scripts":
        project_root = os.path.dirname(project_root)
        logger.info(f"Adjusted project root to: {project_root} (assuming script is in 'scripts' subdir)")

# UMAP parameters
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_COMPONENTS = 2
UMAP_RANDOM_STATE = 42

def create_and_save_diversity_heatmap(scores, grid_shape, output_path, score_type="Hybrid"):
    """Creates and saves a heatmap of diversity scores."""
    logger.info(f"Generating diversity heatmap for {score_type} scores...")
    heatmap = np.full(grid_shape, np.nan, dtype=float)
    
    # The score tuple is ((r,c), hybrid_s, diversity_s, info_r, num_p)
    for (r, c), hybrid_score, _, _, _ in scores:
        center_r, center_c = r + WINDOW_SIZE_R // 2, c + WINDOW_SIZE_C // 2
        if 0 <= center_r < grid_shape[0] and 0 <= center_c < grid_shape[1]:
            heatmap[center_r, center_c] = hybrid_score
            
    if np.all(np.isnan(heatmap)):
        logger.warning("Heatmap is empty, skipping generation.")
        return

    plt.figure(figsize=(12, 10))
    im = plt.imshow(heatmap, cmap='viridis', interpolation='nearest', origin='upper')
    plt.colorbar(im, label=f'{score_type} Score')
    plt.title(f'Visual Diversity Heatmap ({score_type} Score)')
    plt.xlabel("Grid Row")
    plt.ylabel("Grid Column")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    logger.info(f"Diversity heatmap saved to: {output_path}")

def load_data(embeddings_path: str, coords_path: str, patch_tiles_path: str) -> tuple[np.ndarray, np.ndarray, zarr.Array]:
    """Loads ADVANCED FILTERED embeddings, coordinates, and the original patch tile Zarr array."""
    logger.info(f"Loading ADVANCED FILTERED embeddings from: {embeddings_path}")
    if not os.path.exists(embeddings_path):
        logger.error(f"ADVANCED FILTERED Embeddings file not found: {embeddings_path}. Run filter_patch_embeddings_advanced.py first.")
        raise FileNotFoundError(f"ADVANCED FILTERED Embeddings file not found: {embeddings_path}")
    raw_embeddings = zarr.load(embeddings_path)
    
    logger.info(f"Loading ADVANCED FILTERED coordinates from: {coords_path}")
    if not os.path.exists(coords_path):
        logger.error(f"ADVANCED FILTERED Coordinates file not found: {coords_path}. Run filter_patch_embeddings_advanced.py first.")
        raise FileNotFoundError(f"ADVANCED FILTERED Coordinates file not found: {coords_path}")
    patch_coords = zarr.load(coords_path)
    
    logger.info(f"Opening original patch tile Zarr store from: {patch_tiles_path}")
    if not os.path.exists(patch_tiles_path):
        logger.error(f"Patch tiles Zarr file not found: {patch_tiles_path}")
        raise FileNotFoundError(f"Patch tiles Zarr file not found: {patch_tiles_path}")
    patch_tile_store = zarr.open(patch_tiles_path, mode='r')

    if raw_embeddings.shape[0] != patch_coords.shape[0]:
        logger.error(f"Mismatch in number of advanced filtered embeddings ({raw_embeddings.shape[0]}) and coordinates ({patch_coords.shape[0]})")
        raise ValueError("Advanced filtered embeddings and coordinates count mismatch.")
        
    logger.info(f"Loaded {raw_embeddings.shape[0]} advanced filtered embeddings with dimension {raw_embeddings.shape[1] if raw_embeddings.ndim > 1 else 'N/A'}")
    logger.info(f"Loaded {patch_coords.shape[0]} advanced filtered coordinates.")
    logger.info(f"Opened patch tile Zarr store, shape: {patch_tile_store.shape}")
    return raw_embeddings, patch_coords, patch_tile_store

def perform_umap_reduction(embeddings: np.ndarray) -> np.ndarray:
    """Performs UMAP reduction on the given embeddings."""
    if embeddings.shape[0] == 0:
        logger.warning("UMAP input embeddings array is empty. Returning empty array for UMAP reduction.")
        return np.empty((0, UMAP_N_COMPONENTS), dtype=embeddings.dtype)
    if embeddings.shape[0] < UMAP_N_COMPONENTS:
        logger.warning(f"Number of embeddings ({embeddings.shape[0]}) is less than UMAP_N_COMPONENTS ({UMAP_N_COMPONENTS}). Adjusting UMAP parameters or returning as is if 1D.")
        # UMAP may error if n_samples < n_components. For 2D, if n_samples is 1, UMAP will fail.
        # If only 1 sample, it doesn't make sense to run UMAP to 2 components.
        # Return a placeholder or handle as error. For now, we let UMAP try and handle its errors or adjust n_neighbors.
        pass # Let UMAP attempt it; it might have internal handling or n_neighbors adjustment will help.

    logger.info(f"Performing UMAP reduction on {embeddings.shape[0]} embeddings to {UMAP_N_COMPONENTS}D...")
    reducer = UMAP(
        n_neighbors=min(UMAP_N_NEIGHBORS, embeddings.shape[0] - 1) if embeddings.shape[0] > 1 else 1,
        min_dist=UMAP_MIN_DIST,
        n_components=UMAP_N_COMPONENTS,
        random_state=UMAP_RANDOM_STATE,
        verbose=True
    )
    try:
        umap_embeddings = reducer.fit_transform(embeddings)
        logger.info(f"UMAP reduction complete. Output shape: {umap_embeddings.shape}")
        return umap_embeddings
    except Exception as e:
        logger.error(f"Error during UMAP reduction: {e}. Returning empty array.")
        return np.empty((0, UMAP_N_COMPONENTS), dtype=embeddings.dtype)

def calculate_convex_hull_area(points: np.ndarray) -> float:
    """Calculates the area of the convex hull for a set of 2D points."""
    if points.shape[0] < MIN_PATCHES_FOR_CONVEX_HULL:
        return 0.0
    try:
        hull = ConvexHull(points)
        return hull.volume # 'volume' is area for 2D
    except Exception:
        return 0.0

def calculate_shannon_entropy(points: np.ndarray, bins: int, umap_range: list[list[float]]) -> float:
    """
    Calculates the Shannon entropy for a set of 2D points using a consistent global range.
    """
    if points.shape[0] < MIN_PATCHES_FOR_CONVEX_HULL:
        return 0.0
    
    # Create a 2D histogram using the pre-calculated global UMAP range for consistency
    hist, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=bins, range=umap_range)
    
    # Flatten the histogram and calculate probabilities
    total_points = np.sum(hist)
    if total_points == 0:
        return 0.0
    prob_dist = hist.flatten() / total_points
    
    # Calculate Shannon entropy (base 2)
    return entropy(prob_dist, base=2)

def calculate_patch_pixel_std_dev(patch_array: np.ndarray) -> float:
    """Calculates the standard deviation of pixel values for a given patch array.
       Converts to grayscale if the patch is color.
    """
    if patch_array.ndim == 3 and patch_array.shape[-1] in [3, 4]:
        if patch_array.shape[-1] == 4:
            patch_array = patch_array[..., :3]
        gray_patch = np.dot(patch_array[...,:3], [0.299, 0.587, 0.114])
    elif patch_array.ndim == 2:
        gray_patch = patch_array
    else:
        logger.warning(f"Unexpected patch array shape {patch_array.shape} for pixel std dev calc. Returning 0.")
        return 0.0
    return np.std(gray_patch)

def calculate_average_pairwise_distance(points: np.ndarray) -> float:
    """Calculates the average pairwise Euclidean distance for a set of points."""
    if points.shape[0] < 2:
        return 0.0
    # pdist calculates the pairwise distances and returns a condensed distance matrix (1D array)
    distances = pdist(points, 'euclidean')
    return np.mean(distances) if distances.size > 0 else 0.0

def stitch_and_save_patch_region_image(
    top_left_coord: tuple[int, int],
    rank: int,
    region_type: str,
    diversity_score: float,
    hybrid_score: float,
    num_valid_patches_in_window: int,
    informativeness_ratio: float,
    patch_zarr_array: zarr.Array,
    coord_to_patch_info_map: dict,
    output_dir: str
):
    """Stitches original patches for an 8x8 region and saves the resulting image."""
    canvas_height = WINDOW_SIZE_R * PATCH_DIM
    canvas_width = WINDOW_SIZE_C * PATCH_DIM
    if patch_zarr_array.ndim == 5: # (grid_r, grid_c, H, W, C)
        num_channels = patch_zarr_array.shape[-1]
        canvas = np.full((canvas_height, canvas_width, num_channels), 200, dtype=np.uint8)
    elif patch_zarr_array.ndim == 4: # (grid_r, grid_c, H, W) - assuming grayscale from original source
        canvas = np.full((canvas_height, canvas_width), 200, dtype=np.uint8)
        num_channels = 1 # For potential stacking if needed later, though not used directly for grayscale canvas
    else:
        logger.error(f"Unexpected patch_zarr_array ndim: {patch_zarr_array.ndim}. Cannot determine channels for canvas.")
        return

    actual_patches_stitched = 0
    for r_offset in range(WINDOW_SIZE_R):
        for c_offset in range(WINDOW_SIZE_C):
            current_patch_coord_tuple = (top_left_coord[0] + r_offset, top_left_coord[1] + c_offset)
            if current_patch_coord_tuple in coord_to_patch_info_map:
                try:
                    # Accessing specific patch; z_arr_original.shape is (grid_r, grid_c, H, W, C)
                    patch_data = patch_zarr_array[current_patch_coord_tuple[0], current_patch_coord_tuple[1]] 
                    
                    if not np.all(patch_data == 255) and not np.all(patch_data == 0):
                        r_pos = r_offset * PATCH_DIM
                        c_pos = c_offset * PATCH_DIM
                        
                        # Check canvas and patch data dimensions carefully
                        if canvas.ndim == 3 and patch_data.ndim == 3 and canvas.shape[-1] == patch_data.shape[-1]:
                            canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = patch_data
                        elif canvas.ndim == 2 and patch_data.ndim == 2: # Grayscale canvas, grayscale patch
                             canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM] = patch_data
                        elif canvas.ndim == 3 and patch_data.ndim == 2 and canvas.shape[-1] == 3 : # Color canvas, grayscale patch, assume converting patch to RGB
                             canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = np.stack([patch_data]*3, axis=-1)
                        else:
                            logger.warning(f"Dimension/channel mismatch for stitching. Canvas: {canvas.shape}, Patch: {patch_data.shape} at {current_patch_coord_tuple}")
                            continue
                        actual_patches_stitched += 1
                except IndexError:
                    logger.debug(f"Patch at {current_patch_coord_tuple} out of bounds for Zarr array. Common for edge windows.")
                except Exception as e:
                    logger.error(f"Error loading/stitching patch {current_patch_coord_tuple} from Zarr: {e}")

    if actual_patches_stitched == 0:
        logger.info(f"No valid patches found to stitch for region at {top_left_coord}. Skipping image save.")
        return

    try:
        img = Image.fromarray(canvas)
        filename_type = region_type.lower().replace(" ", "_")
        filename = (
            f"original_{filename_type}_rank_{rank}_coord_{top_left_coord[0]}_{top_left_coord[1]}"
            f"_hybridS_{hybrid_score:.2f}_diversityS_{diversity_score:.2f}_infoR_{informativeness_ratio:.2f}"
            f"_patches_{num_valid_patches_in_window}.png"
        )
        output_path = os.path.join(output_dir, filename)
        img.save(output_path)
        logger.info(f"Saved stitched image: {output_path} ({actual_patches_stitched} patches stitched)")
    except Exception as e:
        logger.error(f"Failed to create or save stitched image for {top_left_coord}: {e}")

def select_non_overlapping_regions(
    sorted_scores: list, 
    num_to_select: int, 
    window_size_r: int, 
    window_size_c: int
) -> list:
    """
    Selects a list of regions from a sorted list of scores, ensuring they do not overlap.
    """
    selected_regions = []
    if not sorted_scores:
        return selected_regions

    logger.info(f"Selecting up to {num_to_select} non-overlapping regions...")
    
    for score_entry in sorted_scores:
        if len(selected_regions) >= num_to_select:
            break
            
        candidate_coord = score_entry[0]
        is_overlapping = False
        for selected_entry in selected_regions:
            selected_coord = selected_entry[0]
            
            # Check for overlap: two windows overlap if the distance between their top-left 
            # corners is less than the window size in both dimensions.
            if (abs(candidate_coord[0] - selected_coord[0]) < window_size_r and
                abs(candidate_coord[1] - selected_coord[1]) < window_size_c):
                is_overlapping = True
                break
        
        if not is_overlapping:
            selected_regions.append(score_entry)
            
    logger.info(f"Selected {len(selected_regions)} non-overlapping regions.")
    return selected_regions

def main():
    parser = argparse.ArgumentParser(description="Analyze patch diversity on pre-filtered embeddings.")
    parser.add_argument("--embeddings_path", required=True, help="Path to the advanced filtered embeddings Zarr file.")
    parser.add_argument("--coords_path", required=True, help="Path to the advanced filtered coordinates Zarr file.")
    parser.add_argument("--patch_tiles_path", required=True, help="Path to the original (unfiltered) patch tiles Zarr store.")
    parser.add_argument("--output_ranking_file", required=True, help="Path to save the output text file with ranked regions.")
    parser.add_argument("--plots_output_dir", required=True, help="Directory to save stitched plot images of diverse regions.")
    parser.add_argument("--scoring_method", type=str, default="convexhull", choices=["convexhull", "shannon", "pca_avg_dist"], help="Diversity scoring method to use. Default: convexhull.")
    parser.add_argument("--shannon_bins", type=int, default=16, help="Number of bins per dimension for Shannon entropy calculation. Default: 16.")
    parser.add_argument("--use_pca_for_shannon", type=bool, default=False, help="Use PCA-reduced original embeddings for Shannon entropy instead of UMAP. Default: False.")
    parser.add_argument("--pca_dims", type=int, default=10, help="Number of PCA dimensions for Shannon entropy reduction. Default: 10.")
    parser.add_argument("--bins_per_dim", type=int, default=5, help="Number of bins per dimension for multi-dim histogram in Shannon entropy. Default: 5.")
    parser.add_argument("--pca_dims_dist", type=int, default=50, help="Number of PCA dimensions for pca_avg_dist method. Default: 50.")
    
    args = parser.parse_args()

    logger.info("Starting ADVANCED FILTERED patch diversity analysis script.")
    logger.info(f"Using scoring method: {args.scoring_method}")
    if args.scoring_method == 'shannon':
        logger.info(f"--> Shannon entropy bins per dimension: {args.shannon_bins}")

    raw_embeddings, patch_coords, patch_tile_store = load_data(args.embeddings_path, args.coords_path, args.patch_tiles_path)

    if raw_embeddings.size == 0 or patch_coords.size == 0:
        logger.error("No ADVANCED FILTERED data loaded (embeddings or coordinates are empty). Exiting. Make sure filter_patch_embeddings_advanced.py was run and produced output.")
        sys.exit(1)

    umap_embeddings_2d = perform_umap_reduction(raw_embeddings)
    if umap_embeddings_2d.size == 0 and raw_embeddings.size > 0:
        logger.error("UMAP reduction resulted in an empty array for non-empty input. Cannot proceed.")
        sys.exit(1)
    elif umap_embeddings_2d.size == 0 and raw_embeddings.size == 0:
        logger.warning("UMAP input was empty, so UMAP output is empty. No analysis will be performed.")
        output_ranking_file = args.output_ranking_file
        if not os.path.exists(os.path.dirname(output_ranking_file)):
            os.makedirs(os.path.dirname(output_ranking_file), exist_ok=True)
        with open(output_ranking_file, 'w') as f:
            f.write("No data to rank as input embeddings (advanced filtered) were empty.\n")
        logger.info(f"Empty ranking file written to {output_ranking_file}")
        return

    # For Shannon entropy, a consistent grid is needed. Calculate global UMAP bounds.
    umap_range_for_entropy = None
    if args.scoring_method == "shannon":
        umap_min = np.min(umap_embeddings_2d, axis=0)
        umap_max = np.max(umap_embeddings_2d, axis=0)
        umap_range_for_entropy = [[umap_min[0], umap_max[0]], [umap_min[1], umap_max[1]]]
        logger.info(f"Global UMAP bounds for entropy grid: {umap_range_for_entropy}")

    global_pca = None
    global_pca_ranges = None
    if args.scoring_method == "shannon" and args.use_pca_for_shannon:
        logger.info(f"Fitting global PCA to {args.pca_dims} dimensions for Shannon entropy...")
        global_pca = PCA(n_components=args.pca_dims).fit(raw_embeddings)
        reduced_all = global_pca.transform(raw_embeddings)
        global_pca_ranges = [[np.min(reduced_all[:, d]), np.max(reduced_all[:, d])] for d in range(args.pca_dims)]
        logger.info("Global PCA fit and ranges computed.")

    global_pca_for_dist = None
    if args.scoring_method == "pca_avg_dist":
        logger.info(f"Fitting global PCA to {args.pca_dims_dist} dimensions for average distance calculation...")
        global_pca_for_dist = PCA(n_components=args.pca_dims_dist).fit(raw_embeddings)
        logger.info(f"Global PCA for average distance calculation fit with {global_pca_for_dist.n_components_} components.")

    logger.info("Mapping UMAP embeddings and calculating patch pixel standard deviations (for hybrid score)...")
    coord_to_patch_info_map = {}
    for i, coord_tuple in tqdm(enumerate(map(tuple, patch_coords)), total=patch_coords.shape[0], desc="Processing advanced filtered patches for info map"):
        try:
            patch_image_array = patch_tile_store[coord_tuple[0], coord_tuple[1]]
            pixel_std_dev = calculate_patch_pixel_std_dev(patch_image_array)
            coord_to_patch_info_map[coord_tuple] = {
                'umap': umap_embeddings_2d[i],
                'std_dev': pixel_std_dev,
                'raw': raw_embeddings[i]
            }
        except IndexError:
            logger.warning(f"Coordinate {coord_tuple} out of bounds in patch_tile_store. Skipping.")
        except Exception as e:
            logger.error(f"Error processing patch {coord_tuple} for info map: {e}")
    
    if not coord_to_patch_info_map:
        logger.error("Coordinate to patch info map is empty. This shouldn't happen if advanced filtered data was processed.")
        return

    min_r = patch_coords[:, 0].min() if patch_coords.size > 0 else 0
    max_r = patch_coords[:, 0].max() if patch_coords.size > 0 else 0
    min_c = patch_coords[:, 1].min() if patch_coords.size > 0 else 0
    max_c = patch_coords[:, 1].max() if patch_coords.size > 0 else 0
    logger.info(f"Advanced filtered patch grid extents: r_min={min_r}, r_max={max_r}, c_min={min_c}, c_max={max_c}")

    logger.info(f"Starting sliding window analysis (window size: {WINDOW_SIZE_R}x{WINDOW_SIZE_C})...")
    subregion_scores = []

    # Iterate over all possible top-left corners of the window based on actual filtered patch coordinates
    # This requires careful handling if the filtered patches are sparse.
    # For simplicity, we iterate based on overall grid and check existence in coord_to_patch_info_map.
    # Effective min/max r/c for window starts should consider the actual patch coordinates.
    # The existing loop range (min_r to max_r - WINDOW_SIZE_R + 2) based on filtered coords is reasonable.

    for r_start in tqdm(range(min_r, max_r - WINDOW_SIZE_R + 2), desc="Scanning rows"):
        for c_start in range(min_c, max_c - WINDOW_SIZE_C + 2):
            window_umap_points = []
            window_raw_points = []
            num_informative_patches_in_window = 0 
            num_valid_patches_in_window = 0
            
            for r_offset in range(WINDOW_SIZE_R):
                for c_offset in range(WINDOW_SIZE_C):
                    current_patch_coord = (r_start + r_offset, c_start + c_offset)
                    if current_patch_coord in coord_to_patch_info_map:
                        patch_info = coord_to_patch_info_map[current_patch_coord]
                        window_umap_points.append(patch_info['umap'])
                        window_raw_points.append(patch_info['raw'])
                        num_valid_patches_in_window += 1
                        if patch_info['std_dev'] >= PIXEL_STD_DEV_THRESHOLD_INFORMATIVE:
                            num_informative_patches_in_window += 1
            
            if window_umap_points:
                umap_points_np = np.array(window_umap_points)
                umap_diversity_score = 0.0
                if args.scoring_method == "convexhull":
                    umap_diversity_score = calculate_convex_hull_area(umap_points_np)
                elif args.scoring_method == "shannon":
                    if args.use_pca_for_shannon:
                        if global_pca is not None and len(window_raw_points) >= args.pca_dims:
                            reduced_points = global_pca.transform(np.array(window_raw_points))
                            hist, _ = np.histogramdd(reduced_points, bins=args.bins_per_dim, range=global_pca_ranges)
                            prob_dist = hist.flatten() / np.sum(hist) if np.sum(hist) > 0 else np.zeros_like(hist.flatten())
                            umap_diversity_score = entropy(prob_dist, base=2)
                        else:
                            umap_diversity_score = 0.0
                    else:
                        umap_diversity_score = calculate_shannon_entropy(umap_points_np, args.shannon_bins, umap_range_for_entropy)
                elif args.scoring_method == "pca_avg_dist":
                    raw_points_np = np.array(window_raw_points)
                    if global_pca_for_dist is not None and raw_points_np.shape[0] > 1:
                        reduced_points = global_pca_for_dist.transform(raw_points_np)
                        umap_diversity_score = calculate_average_pairwise_distance(reduced_points)

                window_informativeness_ratio = 0.0
                if num_valid_patches_in_window > 0:
                    window_informativeness_ratio = num_informative_patches_in_window / num_valid_patches_in_window
                hybrid_score = umap_diversity_score * window_informativeness_ratio
                if hybrid_score > 1e-9:
                    subregion_scores.append((
                        (r_start, c_start), 
                        hybrid_score, 
                        umap_diversity_score,
                        window_informativeness_ratio,
                        num_valid_patches_in_window
                    ))
    
    if not subregion_scores:
        logger.warning(f"No subregions with calculable hybrid scores found from advanced filtered data (using {args.scoring_method} method).")
        output_ranking_file = args.output_ranking_file
        if not os.path.exists(os.path.dirname(output_ranking_file)):
            os.makedirs(os.path.dirname(output_ranking_file), exist_ok=True)
        with open(output_ranking_file, 'w') as f:
            f.write(f"No subregions with calculable hybrid scores found from advanced filtered data (using {args.scoring_method} method).\n")
        return

    logger.info(f"Ranking subregions by hybrid score (from advanced filtered data, method={args.scoring_method})...")
    subregion_scores.sort(key=lambda item: item[1], reverse=True)

    logger.info(f"\n--- Top {TOP_N_REGIONS_TO_PRINT} Most Diverse (Hybrid Score, Method: {args.scoring_method}) 8x8 Subregions (ADVANCED FILTERED DATA) ---")
    output_lines = [f"Top {TOP_N_REGIONS_TO_PRINT} Subregions (ADVANCED FILTERED - Top-Left Coord, HybridScore, DiversityScore({args.scoring_method}), InformativenessRatio, NumValidPatches):"]
    for i, ((r, c), hybrid_s, umap_s, info_r, num_p) in enumerate(subregion_scores[:TOP_N_REGIONS_TO_PRINT]):
        line = f"{i+1}. Top-Left: ({r}, {c}), Hybrid: {hybrid_s:.4f}, Diversity: {umap_s:.4f}, InfoRatio: {info_r:.2f}, Patches: {num_p}"
        logger.info(line)
        output_lines.append(line)

    try:
        output_ranking_file = args.output_ranking_file
        os.makedirs(os.path.dirname(output_ranking_file), exist_ok=True)
        with open(output_ranking_file, 'w') as f:
            for line in output_lines:
                f.write(line + "\n")
        logger.info(f"Ranking saved to: {output_ranking_file}")
    except IOError as e:
        logger.error(f"Failed to save ranking to file: {e}")

    logger.info(f"\n--- Generating stitched images for top and least {NUM_REGIONS_TO_PLOT} regions (Hybrid Score, ADVANCED FILTERED) ---")
    plots_output_dir = args.plots_output_dir
    if not os.path.exists(plots_output_dir):
        os.makedirs(plots_output_dir, exist_ok=True)
        logger.info(f"Created plots directory: {plots_output_dir}")

    # Generate and save diversity heatmap
    grid_shape = patch_tile_store.shape[:2]
    heatmap_path = os.path.join(plots_output_dir, f"visual_{args.scoring_method}_diversity_heatmap.png")
    create_and_save_diversity_heatmap(subregion_scores, grid_shape, heatmap_path)

    # Select and plot a set of GEOGRAPHICALLY DIVERSE most diverse regions
    logger.info(f"Selecting {NUM_REGIONS_TO_PLOT} geographically distinct most diverse regions...")
    most_diverse_to_plot = select_non_overlapping_regions(
        sorted_scores=subregion_scores,
        num_to_select=NUM_REGIONS_TO_PLOT,
        window_size_r=WINDOW_SIZE_R,
        window_size_c=WINDOW_SIZE_C
    )
    
    logger.info(f"Plotting {len(most_diverse_to_plot)} most diverse regions (Hybrid Score, ADVANCED FILTERED)...")
    for i, ((r_start, c_start), hybrid_s, umap_s, info_r, num_valid_p) in enumerate(most_diverse_to_plot):
        stitch_and_save_patch_region_image(
            top_left_coord=(r_start, c_start),
            rank=i + 1,
            region_type=f"Most_Hybrid_AdvFilt_{args.scoring_method}",
            diversity_score=umap_s,
            hybrid_score=hybrid_s, 
            num_valid_patches_in_window=num_valid_p,
            informativeness_ratio=info_r, 
            patch_zarr_array=patch_tile_store,
            coord_to_patch_info_map=coord_to_patch_info_map, 
            output_dir=plots_output_dir
        )

    # Select and plot a set of GEOGRAPHICALLY DIVERSE least diverse regions
    logger.info(f"Selecting {NUM_REGIONS_TO_PLOT} geographically distinct least diverse regions...")
    # Scores are sorted high-to-low. Reverse the list to find the least diverse first.
    reversed_scores = [s for s in reversed(subregion_scores) if s[1] > 1e-9]

    least_diverse_to_plot = select_non_overlapping_regions(
        sorted_scores=reversed_scores,
        num_to_select=NUM_REGIONS_TO_PLOT,
        window_size_r=WINDOW_SIZE_R,
        window_size_c=WINDOW_SIZE_C
    )

    logger.info(f"Plotting {len(least_diverse_to_plot)} least diverse regions (Hybrid Score, ADVANCED FILTERED, non-zero)...")
    for i, ((r_start, c_start), hybrid_s, umap_s, info_r, num_valid_p) in enumerate(least_diverse_to_plot):
        stitch_and_save_patch_region_image(
            top_left_coord=(r_start, c_start),
            rank=i + 1,
            region_type=f"Least_Hybrid_AdvFilt_{args.scoring_method}",
            diversity_score=umap_s,
            hybrid_score=hybrid_s, 
            num_valid_patches_in_window=num_valid_p,
            informativeness_ratio=info_r,
            patch_zarr_array=patch_tile_store,
            coord_to_patch_info_map=coord_to_patch_info_map,
            output_dir=plots_output_dir
        )

    logger.info("ADVANCED FILTERED patch diversity analysis complete.")

if __name__ == "__main__":
    main() 