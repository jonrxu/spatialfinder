import os
import sys
import json
import numpy as np
import pandas as pd
import tifffile
import logging
import argparse

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

# Default values (can be overridden by arguments or context)
DEFAULT_SPOT_DIAMETER_FULLRES = 30

def expand_path(path: str) -> str:
    """Expands user directory and resolves to absolute path."""
    return os.path.abspath(os.path.expanduser(path))

def get_crop_origin(wsi_path: str, tissue_positions_path: str, scalefactors_path: str | None) -> tuple[int, int]:
    """
    Calculates and returns the (x0_final, y0_final) coordinates of the cropped image's top-left corner
    relative to the original WSI.
    This logic is extracted from perform_crop_for_stardist.py.
    """
    logger.info(f"Determining crop origin for WSI: {wsi_path}")
    
    spot_diameter_fullres = DEFAULT_SPOT_DIAMETER_FULLRES
    if scalefactors_path and os.path.exists(scalefactors_path):
        try:
            with open(scalefactors_path) as f:
                sf = json.load(f)
                spot_diameter_fullres = sf.get("spot_diameter_fullres", DEFAULT_SPOT_DIAMETER_FULLRES)
            logger.info(f"Using spot_diameter_fullres for padding = {spot_diameter_fullres}")
        except Exception as e:
            logger.warning(f"Could not load scalefactors_json.json from {scalefactors_path}: {e}. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")
    elif scalefactors_path:
        logger.warning(f"Scalefactors file {scalefactors_path} provided but not found. Using default padding.")
    else:
        logger.info(f"Scalefactors file not provided. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")
    
    padding_px = int(spot_diameter_fullres)

    if not os.path.exists(tissue_positions_path):
        logger.error(f"CRITICAL: tissue_positions.parquet not found at {tissue_positions_path}. Cannot determine crop origin.")
        sys.exit(1)

    try:
        tissue_pos_df = pd.read_parquet(tissue_positions_path)
        tissue_spots_df = tissue_pos_df[tissue_pos_df['in_tissue'] == 1]

        if tissue_spots_df.empty:
            logger.error(f"CRITICAL: No spots found with 'in_tissue == 1' in {tissue_positions_path}. Cannot determine crop origin.")
            sys.exit(1)
        
        y0_spots = int(tissue_spots_df['pxl_row_in_fullres'].min())
        y1_spots = int(tissue_spots_df['pxl_row_in_fullres'].max())
        x0_spots = int(tissue_spots_df['pxl_col_in_fullres'].min())
        x1_spots = int(tissue_spots_df['pxl_col_in_fullres'].max())
        
        x0_pre_clip = max(0, x0_spots - padding_px)
        y0_pre_clip = max(0, y0_spots - padding_px)
        x1_pre_clip = x1_spots + padding_px 
        y1_pre_clip = y1_spots + padding_px
        logger.info(f"Calculated crop (pre-clipping): x=[{x0_pre_clip},{x1_pre_clip}], y=[{y0_pre_clip},{y1_pre_clip}]")

    except Exception as e:
        logger.error(f"CRITICAL: Could not process {tissue_positions_path}: {e}. Cannot determine crop origin.")
        sys.exit(1)

    # Get original WSI dimensions to apply final clipping
    try:
        with tifffile.TiffFile(wsi_path) as tif:
            source_page = tif.pages[0]
            img_full_resolution = source_page.asarray(out="memmap")
            img_h, img_w = img_full_resolution.shape[:2]
    except FileNotFoundError:
        logger.error(f"CRITICAL: WSI file not found during crop origin determination: {wsi_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"CRITICAL: Error reading WSI dimensions for crop origin determination: {e}", exc_info=True)
        sys.exit(1)

    x0_final = max(0, x0_pre_clip)
    y0_final = max(0, y0_pre_clip)
    # x1_final = min(img_w, x1_pre_clip) # Not needed for origin
    # y1_final = min(img_h, y1_pre_clip) # Not needed for origin
    
    logger.info(f"Final crop origin (x0_final, y0_final): ({x0_final}, {y0_final}) relative to original WSI.")
    return x0_final, y0_final

def main():
    parser = argparse.ArgumentParser(description="Transform ground truth cell coordinates to cropped image coordinates.")
    parser.add_argument("--wsi_path", type=str, required=True, help="Path to the original WSI file from which the crop was made.")
    parser.add_argument("--tissue_positions_path", type=str, required=True, help="Path to the tissue_positions.parquet file used for cropping.")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional path to the scalefactors_json.json file used for padding during cropping.")
    parser.add_argument("--ground_truth_csv_path", type=str, required=True, help="Path to the input ground truth CSV file (e.g., colon_nucleus_merged.csv).")
    parser.add_argument("--output_csv_path", type=str, required=True, help="Full path to save the transformed ground truth CSV file.")
    
    args = parser.parse_args()

    wsi_path_abs = expand_path(args.wsi_path)
    tissue_positions_path_abs = expand_path(args.tissue_positions_path)
    scalefactors_path_abs = expand_path(args.scalefactors_path) if args.scalefactors_path else None
    ground_truth_csv_path_abs = expand_path(args.ground_truth_csv_path)
    output_csv_path_abs = expand_path(args.output_csv_path)

    # 1. Get the crop origin
    crop_x_origin, crop_y_origin = get_crop_origin(wsi_path_abs, tissue_positions_path_abs, scalefactors_path_abs)

    # 2. Load ground truth data
    logger.info(f"Loading ground truth CSV from: {ground_truth_csv_path_abs}")
    try:
        ground_truth_df = pd.read_csv(ground_truth_csv_path_abs)
    except FileNotFoundError:
        logger.error(f"CRITICAL: Ground truth CSV file not found: {ground_truth_csv_path_abs}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"CRITICAL: Error reading ground truth CSV: {e}", exc_info=True)
        sys.exit(1)

    # Check for required columns
    if 'x_center' not in ground_truth_df.columns or 'y_center' not in ground_truth_df.columns:
        logger.error("CRITICAL: Ground truth CSV must contain 'x_center' and 'y_center' columns.")
        sys.exit(1)

    # 3. Transform coordinates
    logger.info(f"Transforming coordinates using crop origin (x={crop_x_origin}, y={crop_y_origin}).")
    ground_truth_df['x_center_cropped'] = ground_truth_df['x_center'] - crop_x_origin
    ground_truth_df['y_center_cropped'] = ground_truth_df['y_center'] - crop_y_origin

    # Optional: Filter out points that fall outside the cropped image if desired, though usually not necessary
    # as they should be outside the tissue area
    # cropped_image_width = x1_final - x0_final
    # cropped_image_height = y1_final - y0_final
    # ground_truth_df = ground_truth_df[
    #     (ground_truth_df['x_center_cropped'] >= 0) & (ground_truth_df['x_center_cropped'] < cropped_image_width) &
    #     (ground_truth_df['y_center_cropped'] >= 0) & (ground_truth_df['y_center_cropped'] < cropped_image_height)
    # ]
    # logger.info(f"Filtered to {len(ground_truth_df)} points within cropped image boundaries.")

    # 4. Save the transformed data
    os.makedirs(os.path.dirname(output_csv_path_abs), exist_ok=True)
    try:
        ground_truth_df.to_csv(output_csv_path_abs, index=False)
        logger.info(f"Successfully saved transformed ground truth CSV to: {output_csv_path_abs}")
    except Exception as e:
        logger.error(f"CRITICAL: Error saving transformed ground truth CSV: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main() 