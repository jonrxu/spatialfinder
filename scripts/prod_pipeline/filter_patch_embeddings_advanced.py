import argparse
import os
import numpy as np
import zarr
import logging
from tqdm import tqdm
from PIL import Image
import sys

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Default threshold for pixel standard deviation to consider a patch informative
DEFAULT_PIXEL_STD_DEV_THRESHOLD = 10.0

# +++ New Defaults for Advanced Filtering +++
DEFAULT_STRONG_BG_MEAN_INTENSITY_THRESH = 235.0
DEFAULT_STRONG_BG_STD_DEV_THRESH = 20.0
DEFAULT_STRONG_BG_COLOR_CHECK_ENABLED = True
DEFAULT_STRONG_BG_PIXEL_INTENSITY_MIN = 230
DEFAULT_STRONG_BG_PIXEL_COVERAGE_MIN = 0.85
DEFAULT_TISSUE_MIN_STD_DEV_THRESH = 10.0
def calculate_patch_pixel_std_dev(patch_array: np.ndarray) -> float:
    if patch_array.ndim == 3 and patch_array.shape[-1] in [3, 4]:  # Color image
        if patch_array.shape[-1] == 4:
            patch_array = patch_array[..., :3]
        gray_patch = np.dot(patch_array[..., :3], [0.299, 0.587, 0.114])
    elif patch_array.ndim == 2:  # Already grayscale
        gray_patch = patch_array
    else: # Should not happen with valid image patches
        logger.warning(f"Unexpected patch array shape {patch_array.shape} for pixel std dev calc. Returning 0.")
        return 0.0 
    return np.std(gray_patch)

def get_grayscale_mean_intensity(patch_array: np.ndarray) -> float:
    """Calculates the mean intensity of a grayscale version of the patch array."""
    if patch_array.ndim == 3 and patch_array.shape[-1] in [3, 4]:  # Color image
        if patch_array.shape[-1] == 4:
            patch_array = patch_array[..., :3]
        gray_patch = np.dot(patch_array[..., :3], [0.299, 0.587, 0.114])
    elif patch_array.ndim == 2:  # Already grayscale
        gray_patch = patch_array
    else: # Should not happen with valid image patches
        logger.warning(f"Unexpected patch array shape {patch_array.shape} for mean intensity calc. Returning 0.")
        return 0.0 
    return np.mean(gray_patch)

def get_strong_bg_color_coverage(patch_array: np.ndarray, pixel_intensity_min: int) -> float:
    """Calculates the fraction of pixels in the patch that are above pixel_intensity_min in all color channels."""
    if patch_array.ndim != 3 or patch_array.shape[-1] < 3: # Expects RGB or RGBA
        logger.warning(f"Unexpected patch array shape {patch_array.shape} for color coverage. Returning 0.")
        return 0.0 
    
    # Consider only RGB channels
    rgb_patch = patch_array[..., :3]
    
    # Create a boolean mask where all channels are >= pixel_intensity_min
    is_bg_pixel = np.all(rgb_patch >= pixel_intensity_min, axis=-1)
    
    coverage = np.mean(is_bg_pixel)
    return coverage

def main():
    parser = argparse.ArgumentParser(description="Filter MUSK embeddings based on advanced patch characteristics (two-tier).")
    
    # Input file arguments
    parser.add_argument(
        "--raw_embeddings_path", type=str, required=True,
        help="Path to the raw (unfiltered) embeddings Zarr file."
    )
    parser.add_argument(
        "--coords_path", type=str, required=True,
        help="Path to the patch coordinates Zarr file corresponding to raw embeddings."
    )
    parser.add_argument(
        "--patch_tiles_path", type=str, required=True,
        help="Path to the Zarr store containing the original patch image tiles."
    )

    # Output file arguments
    parser.add_argument(
        "--output_filtered_embeddings_path", type=str, required=True,
        help="Path to save the filtered embeddings Zarr file."
    )
    parser.add_argument(
        "--output_filtered_coords_path", type=str, required=True,
        help="Path to save the filtered patch coordinates Zarr file."
    )
    
    # Deprecated argument (retained for backward compatibility if scripts directly call it, but not used by new logic)
    parser.add_argument(
        "--std_dev_threshold", type=float, 
        default=DEFAULT_PIXEL_STD_DEV_THRESHOLD,
        help="DEPRECATED. Use --tissue_min_std_dev_thresh for Tier 2 filtering."
    )

    # New Arguments for Advanced Filtering
    parser.add_argument(
        "--strong_bg_mean_intensity_thresh", type=float, default=DEFAULT_STRONG_BG_MEAN_INTENSITY_THRESH,
        help="Mean grayscale intensity above which a patch is considered a candidate for strong background (Tier 1)."
    )
    parser.add_argument(
        "--strong_bg_std_dev_thresh", type=float, default=DEFAULT_STRONG_BG_STD_DEV_THRESH,
        help="Standard deviation below which a bright patch (Tier 1 candidate) is confirmed as strong background."
    )
    parser.add_argument(
        "--strong_bg_color_check_enabled", type=lambda x: (str(x).lower() == 'true'), 
        default=DEFAULT_STRONG_BG_COLOR_CHECK_ENABLED,
        help="Enable explicit color check for strong background identification (Tier 1 True/False)."
    )
    parser.add_argument(
        "--strong_bg_pixel_intensity_min", type=int, default=DEFAULT_STRONG_BG_PIXEL_INTENSITY_MIN,
        help="Minimum R,G,B value for a pixel to be 'white-ish' (Tier 1 color check)."
    )
    parser.add_argument(
        "--strong_bg_pixel_coverage_min", type=float, default=DEFAULT_STRONG_BG_PIXEL_COVERAGE_MIN,
        help="Minimum fraction of 'white-ish' pixels for Tier 1 color check."
    )
    parser.add_argument(
        "--tissue_min_std_dev_thresh", type=float, default=DEFAULT_TISSUE_MIN_STD_DEV_THRESH,
        help="Standard deviation below which a patch (not caught by Tier 1) is considered uninformative (Tier 2)."
    )

    args = parser.parse_args()

    logger.info("Starting ADVANCED patch embedding filtering process (two-tier)...")
    logger.info(f"Input Raw embeddings path: {args.raw_embeddings_path}")
    logger.info(f"Input Coordinates path: {args.coords_path}")
    logger.info(f"Input Patch tiles path: {args.patch_tiles_path}")
    logger.info(f"Output Filtered Embeddings path: {args.output_filtered_embeddings_path}")
    logger.info(f"Output Filtered Coordinates path: {args.output_filtered_coords_path}")
    logger.info(f"--- Tier 1: Strong Background Detection ---")
    logger.info(f"  Mean Intensity Threshold (for BG candidate): {args.strong_bg_mean_intensity_thresh}")
    logger.info(f"  Std Dev Threshold (for bright BG patch): {args.strong_bg_std_dev_thresh}")
    logger.info(f"  Color Check Enabled: {args.strong_bg_color_check_enabled}")
    if args.strong_bg_color_check_enabled:
        logger.info(f"    Pixel Intensity Min (for color check): {args.strong_bg_pixel_intensity_min}")
        logger.info(f"    Pixel Coverage Min (for color check): {args.strong_bg_pixel_coverage_min}")
    logger.info(f"--- Tier 2: General Low-Variance (Non-BG) Tissue ---")
    logger.info(f"  Min Std Dev Threshold (for other tissue): {args.tissue_min_std_dev_thresh}")

    # Load data
    try:
        logger.info("Loading raw embeddings...")
        raw_embeddings = zarr.load(args.raw_embeddings_path)
        logger.info(f"Loaded {raw_embeddings.shape[0]} raw embeddings.")

        logger.info("Loading coordinates...")
        patch_coords = zarr.load(args.coords_path)
        logger.info(f"Loaded {patch_coords.shape[0]} coordinates.")

        logger.info("Opening patch tile Zarr store...")
        patch_tile_store = zarr.open(args.patch_tiles_path, mode='r')
        logger.info(f"Opened patch tile store with shape: {patch_tile_store.shape}")

    except FileNotFoundError as e:
        logger.error(f"Error loading input files: {e}. Please check paths.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An unexpected error occurred during data loading: {e}")
        sys.exit(1)

    if raw_embeddings.shape[0] != patch_coords.shape[0]:
        logger.error(
            f"Mismatch in number of embeddings ({raw_embeddings.shape[0]}) "
            f"and coordinates ({patch_coords.shape[0]}). Cannot proceed."
        )
        sys.exit(1)
    
    if raw_embeddings.shape[0] == 0:
        logger.warning("Input embeddings array is empty. No filtering will be performed.")
        # Save empty arrays to output paths
        os.makedirs(os.path.dirname(args.output_filtered_embeddings_path), exist_ok=True)
        zarr.save_array(args.output_filtered_embeddings_path, np.array([]), chunks=True)
        os.makedirs(os.path.dirname(args.output_filtered_coords_path), exist_ok=True)
        zarr.save_array(args.output_filtered_coords_path, np.array([]), chunks=True)
        logger.info("Saved empty advanced filtered arrays as input was empty.")
        return

    logger.info("Filtering patches with advanced two-tier logic...")
    informative_indices = []
    filtered_by_tier1 = 0
    filtered_by_tier2 = 0

    for i in tqdm(range(patch_coords.shape[0]), desc="Analyzing patches"):
        coord_tuple = tuple(patch_coords[i])
        try:
            patch_image_array = patch_tile_store[coord_tuple[0], coord_tuple[1]]
            
            grayscale_std_dev = calculate_patch_pixel_std_dev(patch_image_array)
            grayscale_mean_intensity = get_grayscale_mean_intensity(patch_image_array)

            # Tier 1: Strong Background Identification
            is_strong_background = False
            if grayscale_mean_intensity >= args.strong_bg_mean_intensity_thresh and \
               grayscale_std_dev < args.strong_bg_std_dev_thresh:
                
                if args.strong_bg_color_check_enabled:
                    color_coverage = get_strong_bg_color_coverage(patch_image_array, args.strong_bg_pixel_intensity_min)
                    if color_coverage >= args.strong_bg_pixel_coverage_min:
                        is_strong_background = True
                else: # Color check disabled, mean intensity and std dev are enough for Tier 1
                    is_strong_background = True
            
            if is_strong_background:
                filtered_by_tier1 += 1
                continue # Skip this patch, move to the next one

            # Tier 2: General Low-Variance (Non-Background) Patch Removal
            if grayscale_std_dev < args.tissue_min_std_dev_thresh:
                filtered_by_tier2 += 1
                continue # Skip this patch

            # If not filtered by Tier 1 or Tier 2, it's informative
            informative_indices.append(i)

        except IndexError:
            logger.warning(f"Coordinate {coord_tuple} (index {i}) out of bounds in patch_tile_store. Skipping.")
        except Exception as e:
            logger.error(f"Error processing patch at coord {coord_tuple} (index {i}): {e}")

    num_raw_patches = raw_embeddings.shape[0]
    num_filtered_patches = len(informative_indices)
    logger.info(f"Identified {num_filtered_patches} informative patches out of {num_raw_patches}.")
    logger.info(f"  Patches filtered by Tier 1 (Strong Background): {filtered_by_tier1}")
    logger.info(f"  Patches filtered by Tier 2 (Other Low-Variance): {filtered_by_tier2}")
    logger.info(f"  Total patches filtered: {filtered_by_tier1 + filtered_by_tier2}")

    if not informative_indices:
        logger.warning("No informative patches found after filtering. Output will be empty.")
        filtered_embeddings = np.empty((0, raw_embeddings.shape[1] if raw_embeddings.ndim > 1 and raw_embeddings.shape[0] > 0 else 0), dtype=raw_embeddings.dtype)
        filtered_coords = np.empty((0, patch_coords.shape[1] if patch_coords.ndim > 1 and patch_coords.shape[0] > 0 else 0), dtype=patch_coords.dtype)
    else:
        filtered_embeddings = raw_embeddings[informative_indices]
        filtered_coords = patch_coords[informative_indices]

    logger.info(f"Shape of advanced filtered embeddings: {filtered_embeddings.shape}")
    logger.info(f"Shape of advanced filtered coordinates: {filtered_coords.shape}")

    try:
        logger.info(f"Saving advanced filtered embeddings to: {args.output_filtered_embeddings_path}")
        os.makedirs(os.path.dirname(args.output_filtered_embeddings_path), exist_ok=True)
        zarr.save_array(args.output_filtered_embeddings_path, filtered_embeddings, 
                        chunks=(1000, filtered_embeddings.shape[1] if filtered_embeddings.ndim > 1 and filtered_embeddings.shape[0] > 0 else None) if filtered_embeddings.size > 0 else True)
        
        logger.info(f"Saving advanced filtered coordinates to: {args.output_filtered_coords_path}")
        os.makedirs(os.path.dirname(args.output_filtered_coords_path), exist_ok=True)
        zarr.save_array(args.output_filtered_coords_path, filtered_coords, 
                        chunks=(1000, filtered_coords.shape[1] if filtered_coords.ndim > 1 and filtered_coords.shape[0] > 0 else None) if filtered_coords.size > 0 else True)
        logger.info("Advanced filtered data saved successfully.")
    except Exception as e:
        logger.error(f"An error occurred while saving advanced filtered data: {e}")

    logger.info("Advanced patch embedding filtering process complete.")

if __name__ == "__main__":
    main() 