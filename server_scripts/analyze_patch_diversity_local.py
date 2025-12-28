import os
import numpy as np
import zarr
from umap import UMAP
from scipy.spatial import ConvexHull
from tqdm import tqdm
import logging
import matplotlib.pyplot as plt
from PIL import Image

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Configuration ---
WINDOW_SIZE_R = 8
WINDOW_SIZE_C = 8
MIN_PATCHES_FOR_CONVEX_HULL = 3 # Minimum number of patches in a window to calculate convex hull area
TOP_N_REGIONS_TO_PRINT_CONSOLE = 20 # For console logging
NUM_REGIONS_TO_PLOT = 5 # Number of top/bottom regions to plot example images for
PATCH_DIM = 224 # Dimension of a single patch image
PIXEL_STD_DEV_THRESHOLD_INFORMATIVE = 10.0 # Patches below this std dev are considered "non-informative"

# Determine project root based on script location
try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_script_dir, ".."))
except NameError:
    project_root = os.path.abspath(os.getcwd())
    logger.warning(f"__file__ not defined, assuming project root is current working directory: {project_root}")
    if os.path.basename(project_root) == "scripts" or os.path.basename(project_root) == "server_scripts":
        project_root = os.path.dirname(project_root)
        logger.info(f"Adjusted project root to: {project_root}")


RAW_EMBEDDINGS_PATH = os.path.join(project_root, "visium_data/Visium_HD_modal_embeddings.zarr")
COORDS_PATH = os.path.join(project_root, "visium_data/Visium_HD_modal_embedding_coords.zarr")
# Updated output file names for local version
OUTPUT_RANKING_FILE = os.path.join(project_root, "visium_data/ranked_diverse_subregions_hybrid_score_local.txt")
PLOTS_OUTPUT_DIR = os.path.join(project_root, "figures", "diversity_analysis_hybrid_score_local")
PATCH_TILES_ZARR_PATH = os.path.join(project_root, "visium_data/Visium_HD_crop_tiles.zarr")

# UMAP parameters (consistent with local_process_patches.py)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_COMPONENTS = 2
UMAP_RANDOM_STATE = 42

def load_data(embeddings_path: str, coords_path: str, patch_tiles_path: str) -> tuple[np.ndarray, np.ndarray, zarr.Array]:
    """Loads embeddings, coordinates from Zarr stores, and the patch tile Zarr array."""
    logger.info(f"Loading raw embeddings from: {embeddings_path}")
    if not os.path.exists(embeddings_path):
        logger.error(f"Embeddings file not found: {embeddings_path}")
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    raw_embeddings = zarr.load(embeddings_path)
    
    logger.info(f"Loading coordinates from: {coords_path}")
    if not os.path.exists(coords_path):
        logger.error(f"Coordinates file not found: {coords_path}")
        raise FileNotFoundError(f"Coordinates file not found: {coords_path}")
    patch_coords = zarr.load(coords_path)
    
    logger.info(f"Opening patch tile Zarr store from: {patch_tiles_path}")
    if not os.path.exists(patch_tiles_path):
        logger.error(f"Patch tiles Zarr file not found: {patch_tiles_path}")
        raise FileNotFoundError(f"Patch tiles Zarr file not found: {patch_tiles_path}")
    patch_tile_store = zarr.open(patch_tiles_path, mode='r')

    if raw_embeddings.shape[0] != patch_coords.shape[0]:
        logger.error(f"Mismatch in number of embeddings ({raw_embeddings.shape[0]}) and coordinates ({patch_coords.shape[0]})")
        raise ValueError("Embeddings and coordinates count mismatch.")
        
    logger.info(f"Loaded {raw_embeddings.shape[0]} embeddings with dimension {raw_embeddings.shape[1]}")
    logger.info(f"Loaded {patch_coords.shape[0]} coordinates.")
    logger.info(f"Opened patch tile Zarr store, shape: {patch_tile_store.shape}")
    return raw_embeddings, patch_coords, patch_tile_store

def perform_umap_reduction(embeddings: np.ndarray) -> np.ndarray:
    """Performs UMAP reduction on the given embeddings."""
    logger.info(f"Performing UMAP reduction on {embeddings.shape[0]} embeddings to {UMAP_N_COMPONENTS}D...")
    reducer = UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=UMAP_N_COMPONENTS,
        random_state=UMAP_RANDOM_STATE,
        verbose=True
    )
    umap_embeddings = reducer.fit_transform(embeddings)
    logger.info(f"UMAP reduction complete. Output shape: {umap_embeddings.shape}")
    return umap_embeddings

def calculate_convex_hull_area(points: np.ndarray) -> float:
    """Calculates the area of the convex hull for a set of 2D points."""
    if points.shape[0] < MIN_PATCHES_FOR_CONVEX_HULL:
        return 0.0
    try:
        hull = ConvexHull(points)
        return hull.volume # 'volume' is area for 2D
    except Exception:
        return 0.0

def calculate_patch_pixel_std_dev(patch_array: np.ndarray) -> float:
    """Calculates the standard deviation of pixel values for a given patch array.
       Converts to grayscale if the patch is color.
    """
    if patch_array.ndim == 3 and patch_array.shape[-1] in [3, 4]:
        if patch_array.shape[-1] == 4:
            patch_array = patch_array[:, :, :3]
        gray_patch = np.dot(patch_array[...,:3], [0.299, 0.587, 0.114])
    elif patch_array.ndim == 2:
        gray_patch = patch_array
    else:
        logger.warning(f"Unexpected patch array shape {patch_array.shape} for pixel std dev calc. Returning 0.")
        return 0.0
    return np.std(gray_patch)

def stitch_and_save_patch_region_image(
    top_left_coord: tuple[int, int],
    rank: int,
    region_type: str,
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
    if patch_zarr_array.ndim == 5:
        num_channels = patch_zarr_array.shape[-1]
        canvas = np.full((canvas_height, canvas_width, num_channels), 200, dtype=np.uint8) 
    elif patch_zarr_array.ndim == 4:
        canvas = np.full((canvas_height, canvas_width), 200, dtype=np.uint8)
    else:
        logger.error(f"Unexpected patch_zarr_array ndim: {patch_zarr_array.ndim}. Cannot determine channels.")
        return

    actual_patches_stitched = 0
    for r_offset in range(WINDOW_SIZE_R):
        for c_offset in range(WINDOW_SIZE_C):
            current_patch_coord_tuple = (top_left_coord[0] + r_offset, top_left_coord[1] + c_offset)
            if current_patch_coord_tuple in coord_to_patch_info_map:
                try:
                    patch_data = patch_zarr_array[current_patch_coord_tuple[0], current_patch_coord_tuple[1], :, :, :]
                    if not np.all(patch_data == 255) and not np.all(patch_data == 0):
                        r_pos = r_offset * PATCH_DIM
                        c_pos = c_offset * PATCH_DIM
                        if canvas.ndim == 3 and patch_data.ndim == 3: # Color canvas, color patch
                            canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = patch_data
                        elif canvas.ndim == 2 and patch_data.ndim == 2: # Grayscale canvas, grayscale patch
                             canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM] = patch_data
                        elif canvas.ndim == 3 and patch_data.ndim == 2: # Color canvas, grayscale patch
                             canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = np.stack([patch_data]*num_channels, axis=-1)
                        else: # Mismatch
                            logger.warning(f"Dimension mismatch for stitching canvas ({canvas.ndim}D) and patch_data ({patch_data.ndim}D) at {current_patch_coord_tuple}")
                            continue
                        actual_patches_stitched += 1
                except IndexError:
                    logger.debug(f"Patch at {current_patch_coord_tuple} out of bounds for Zarr array. Skipping.") # Debug for plotting
                except Exception as e:
                    logger.error(f"Error loading patch {current_patch_coord_tuple} from Zarr for stitching: {e}")

    if actual_patches_stitched == 0:
        logger.info(f"No valid patches found to stitch for region at {top_left_coord} for plotting. Skipping image save.")
        return

    try:
        img = Image.fromarray(canvas)
        filename_type = region_type.lower().replace(" ", "_")
        filename = (
            f"original_{filename_type}_rank_{rank}_coord_{top_left_coord[0]}_{top_left_coord[1]}"
            f"_hybridS_{hybrid_score:.4f}_infoR_{informativeness_ratio:.2f}_patches_{num_valid_patches_in_window}.png"
        )
        output_path = os.path.join(output_dir, filename)
        img.save(output_path)
        logger.info(f"Saved stitched image: {output_path} ({actual_patches_stitched} patches stitched)")
    except Exception as e:
        logger.error(f"Failed to create or save stitched image for {top_left_coord}: {e}")

def main():
    logger.info("Starting local patch diversity analysis script.")
    os.makedirs(os.path.dirname(OUTPUT_RANKING_FILE), exist_ok=True)
    os.makedirs(PLOTS_OUTPUT_DIR, exist_ok=True)

    raw_embeddings, patch_coords, patch_tile_store = load_data(RAW_EMBEDDINGS_PATH, COORDS_PATH, PATCH_TILES_ZARR_PATH)

    if raw_embeddings.size == 0 or patch_coords.size == 0:
        logger.error("No data loaded. Exiting.")
        return

    umap_embeddings_2d = perform_umap_reduction(raw_embeddings)

    logger.info("Mapping UMAP embeddings and calculating patch pixel standard deviations...")
    coord_to_patch_info_map = {}
    for i, coord_tuple_original in tqdm(enumerate(map(tuple, patch_coords)), total=patch_coords.shape[0], desc="Processing patches for info map"):
        try:
            patch_image_array = patch_tile_store[coord_tuple_original[0], coord_tuple_original[1], :, :, :]
            pixel_std_dev = 0.0
            if not np.all(patch_image_array == 255) and not np.all(patch_image_array == 0):
                pixel_std_dev = calculate_patch_pixel_std_dev(patch_image_array)
            
            coord_to_patch_info_map[coord_tuple_original] = {
                'umap': umap_embeddings_2d[i],
                'std_dev': pixel_std_dev
            }
        except IndexError:
            logger.warning(f"Coordinate {coord_tuple_original} out of bounds in patch_tile_store during info map creation. Skipping.")
        except Exception as e:
            logger.error(f"Error processing patch {coord_tuple_original} for info map: {e}")
    
    if not coord_to_patch_info_map:
        logger.error("Coordinate to patch info map is empty. Exiting.")
        return

    min_r, max_r = patch_coords[:, 0].min(), patch_coords[:, 0].max()
    min_c, max_c = patch_coords[:, 1].min(), patch_coords[:, 1].max()
    logger.info(f"Patch grid extents: r=[{min_r}-{max_r}], c=[{min_c}-{max_c}]")

    logger.info(f"Starting sliding window analysis (window size: {WINDOW_SIZE_R}x{WINDOW_SIZE_C})...")
    subregion_scores = []

    for r_start in tqdm(range(min_r, max_r - WINDOW_SIZE_R + 2), desc="Scanning rows"):
        for c_start in range(min_c, max_c - WINDOW_SIZE_C + 2):
            window_umap_points = []
            num_informative_patches_in_window = 0
            num_valid_patches_in_window = 0
            
            for r_offset in range(WINDOW_SIZE_R):
                for c_offset in range(WINDOW_SIZE_C):
                    current_patch_coord = (r_start + r_offset, c_start + c_offset)
                    if current_patch_coord in coord_to_patch_info_map:
                        patch_info = coord_to_patch_info_map[current_patch_coord]
                        window_umap_points.append(patch_info['umap'])
                        num_valid_patches_in_window += 1
                        if patch_info['std_dev'] >= PIXEL_STD_DEV_THRESHOLD_INFORMATIVE:
                            num_informative_patches_in_window += 1
            
            if num_valid_patches_in_window >= MIN_PATCHES_FOR_CONVEX_HULL : # Ensure enough patches for meaningful calculation
                umap_diversity_score = calculate_convex_hull_area(np.array(window_umap_points))
                window_informativeness_ratio = num_informative_patches_in_window / num_valid_patches_in_window if num_valid_patches_in_window > 0 else 0.0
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
        logger.warning("No subregions with calculable hybrid scores found. Check data or windowing logic.")
        return

    logger.info(f"Ranking {len(subregion_scores)} subregions by hybrid score...")
    subregion_scores.sort(key=lambda item: item[1], reverse=True)

    logger.info(f"\n--- Top {min(TOP_N_REGIONS_TO_PRINT_CONSOLE, len(subregion_scores))} Most Diverse (Hybrid Score) Subregions (Console Log) ---")
    for i, ((r, c), hybrid_s, umap_s, info_r, num_p) in enumerate(subregion_scores[:TOP_N_REGIONS_TO_PRINT_CONSOLE]):
        logger.info(f"{i+1}. Top-Left: ({r}, {c}), Hybrid: {hybrid_s:.4f}, UMAPDiv: {umap_s:.4f}, InfoRatio: {info_r:.2f}, Patches: {num_p}")

    logger.info(f"\n--- Saving full ranking of {len(subregion_scores)} subregions to {OUTPUT_RANKING_FILE} ---")
    output_lines_to_file = [f"Rank,TopLeft_R,TopLeft_C,HybridScore,UMAPDiversity,InformativenessRatio,NumValidPatchesInWindow"]
    for i, ((r, c), hybrid_s, umap_s, info_r, num_p) in enumerate(subregion_scores):
        line = f"{i+1},{r},{c},{hybrid_s:.6f},{umap_s:.6f},{info_r:.4f},{num_p}"
        output_lines_to_file.append(line)
    
    try:
        with open(OUTPUT_RANKING_FILE, 'w') as f:
            for line in output_lines_to_file:
                f.write(line + "\n")
        logger.info(f"Full ranking saved to: {OUTPUT_RANKING_FILE}")
    except IOError as e:
        logger.error(f"Failed to save full ranking to file: {e}")

    logger.info(f"\n--- Generating stitched images for top and least {NUM_REGIONS_TO_PLOT} regions (Hybrid Score) for visual inspection ---")
    
    logger.info(f"Plotting {NUM_REGIONS_TO_PLOT} most diverse regions (Hybrid Score)...")
    for i, ((r_start, c_start), hybrid_s, umap_s, info_r, num_valid_p) in enumerate(subregion_scores[:NUM_REGIONS_TO_PLOT]):
        stitch_and_save_patch_region_image(
            top_left_coord=(r_start, c_start), rank=i + 1, region_type="Most_Hybrid",
            hybrid_score=hybrid_s, num_valid_patches_in_window=num_valid_p, informativeness_ratio=info_r, 
            patch_zarr_array=patch_tile_store, coord_to_patch_info_map=coord_to_patch_info_map, 
            output_dir=PLOTS_OUTPUT_DIR
        )

    logger.info(f"Plotting {NUM_REGIONS_TO_PLOT} least diverse regions (Hybrid Score, non-zero)...")
    least_diverse_candidates_hybrid = [s for s in subregion_scores if s[1] > 1e-9] # Should be all of them now
    least_diverse_to_plot_hybrid = least_diverse_candidates_hybrid[-NUM_REGIONS_TO_PLOT:]
    
    # The rank for "least diverse" should be relative to the bottom of the list
    total_ranked_regions = len(least_diverse_candidates_hybrid)
    for i, ((r_start, c_start), hybrid_s, umap_s, info_r, num_valid_p) in enumerate(reversed(least_diverse_to_plot_hybrid)):
        rank_from_bottom = i + 1 
        overall_rank = total_ranked_regions - i 
        stitch_and_save_patch_region_image(
            top_left_coord=(r_start, c_start), rank=overall_rank, region_type="Least_Hybrid", # Using overall_rank for filename consistency
            hybrid_score=hybrid_s, num_valid_patches_in_window=num_valid_p, informativeness_ratio=info_r,
            patch_zarr_array=patch_tile_store, coord_to_patch_info_map=coord_to_patch_info_map,
            output_dir=PLOTS_OUTPUT_DIR
        )

    logger.info("Local patch diversity analysis complete.")

if __name__ == "__main__":
    # Ensure the main function is wrapped or called within this block
    # if you want to set up logging or other script-level setups specifically for direct execution.
    # logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s') # Already at top level
    
    # Ensure output directories exist (moved to main() for better control during script run)
    # os.makedirs(os.path.dirname(OUTPUT_RANKING_FILE), exist_ok=True)
    # os.makedirs(PLOTS_OUTPUT_DIR, exist_ok=True)
    
    logger.info(f"Executing main function from: {__file__}")
    main() 