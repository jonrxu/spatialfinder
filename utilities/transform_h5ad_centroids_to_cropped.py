import os
import sys
import json
import argparse
import logging

import numpy as np
import pandas as pd
import tifffile
import anndata as ad

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

DEFAULT_SPOT_DIAMETER_FULLRES = 30
def expand_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))
def get_crop_origin(wsi_path: str, tissue_positions_path: str, scalefactors_path: str | None) -> tuple[int, int]:
    logger.info(f"Determining crop origin for WSI: {wsi_path}")

    spot_diameter_fullres = DEFAULT_SPOT_DIAMETER_FULLRES
    if scalefactors_path and os.path.exists(scalefactors_path):
        try:
            with open(scalefactors_path) as f:
                sf = json.load(f)
                spot_diameter_fullres = sf.get("spot_diameter_fullres", DEFAULT_SPOT_DIAMETER_FULLRES)
            logger.info(f"Using spot_diameter_fullres for padding = {spot_diameter_fullres}")
        except Exception as e:
            logger.warning(
                f"Could not load scalefactors from {scalefactors_path}: {e}. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}."
            )
    elif scalefactors_path:
        logger.warning(f"Scalefactors file {scalefactors_path} provided but not found. Using default padding.")
    else:
        logger.info(f"Scalefactors file not provided. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")

    padding_px = int(spot_diameter_fullres)

    if not os.path.exists(tissue_positions_path):
        logger.error(
            f"CRITICAL: tissue_positions.parquet not found at {tissue_positions_path}. Cannot determine crop origin."
        )
        sys.exit(1)

    try:
        tissue_pos_df = pd.read_parquet(tissue_positions_path)
        tissue_spots_df = tissue_pos_df[tissue_pos_df['in_tissue'] == 1]
        if tissue_spots_df.empty:
            logger.error(
                f"CRITICAL: No spots found with 'in_tissue == 1' in {tissue_positions_path}. Cannot determine crop origin."
            )
            sys.exit(1)

        y0_spots = int(tissue_spots_df['pxl_row_in_fullres'].min())
        y1_spots = int(tissue_spots_df['pxl_row_in_fullres'].max())
        x0_spots = int(tissue_spots_df['pxl_col_in_fullres'].min())
        x1_spots = int(tissue_spots_df['pxl_col_in_fullres'].max())

        x0_pre_clip = max(0, x0_spots - padding_px)
        y0_pre_clip = max(0, y0_spots - padding_px)
        x1_pre_clip = x1_spots + padding_px
        y1_pre_clip = y1_spots + padding_px
        logger.info(
            f"Calculated crop (pre-clipping): x=[{x0_pre_clip},{x1_pre_clip}], y=[{y0_pre_clip},{y1_pre_clip}]"
        )
    except Exception as e:
        logger.error(f"CRITICAL: Could not process {tissue_positions_path}: {e}. Cannot determine crop origin.")
        sys.exit(1)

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
    logger.info(f"Final crop origin: ({x0_final}, {y0_final})")
    return x0_final, y0_final
def main():
    parser = argparse.ArgumentParser(description="Add cropped centroids to an AnnData .h5ad from global coordinates.")
    parser.add_argument("--in_h5ad_path", type=str, required=True, help="Path to input .h5ad")
    parser.add_argument("--out_h5ad_path", type=str, required=True, help="Path to write output .h5ad with cropped centroids")
    parser.add_argument("--wsi_path", type=str, required=True, help="Path to the original WSI TIFF file")
    parser.add_argument("--tissue_positions_path", type=str, required=True, help="Path to tissue_positions.parquet")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional scalefactors JSON path")
    parser.add_argument("--x_col", type=str, default="x_centroid", help="Column in .obs with global X")
    parser.add_argument("--y_col", type=str, default="y_centroid", help="Column in .obs with global Y")
    parser.add_argument("--out_x_col", type=str, default="x_centroid_cropped", help="Name of output X column")
    parser.add_argument("--out_y_col", type=str, default="y_centroid_cropped", help="Name of output Y column")

    args = parser.parse_args()

    in_h5ad = expand_path(args.in_h5ad_path)
    out_h5ad = expand_path(args.out_h5ad_path)
    wsi_path = expand_path(args.wsi_path)
    tissue_positions_path = expand_path(args.tissue_positions_path)
    scalefactors_path = expand_path(args.scalefactors_path) if args.scalefactors_path else None

    # 1) Compute crop origin
    x0, y0 = get_crop_origin(wsi_path, tissue_positions_path, scalefactors_path)

    # 2) Load AnnData
    logger.info(f"Loading AnnData: {in_h5ad}")
    try:
        adata = ad.read_h5ad(in_h5ad)
    except FileNotFoundError:
        logger.error(f"CRITICAL: .h5ad not found: {in_h5ad}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"CRITICAL: Failed to read .h5ad: {e}", exc_info=True)
        sys.exit(1)

    # 3) Validate columns
    for col in (args.x_col, args.y_col):
        if col not in adata.obs.columns:
            logger.error(f"CRITICAL: Missing column in .obs: {col}")
            sys.exit(1)

    # 4) Compute cropped coordinates
    logger.info(f"Transforming {args.x_col},{args.y_col} -> {args.out_x_col},{args.out_y_col} using origin=({x0},{y0})")
    x_global = adata.obs[args.x_col].to_numpy()
    y_global = adata.obs[args.y_col].to_numpy()

    x_cropped = x_global - x0
    y_cropped = y_global - y0

    adata.obs[args.out_x_col] = x_cropped
    adata.obs[args.out_y_col] = y_cropped

    # 5) Save
    os.makedirs(os.path.dirname(out_h5ad), exist_ok=True)
    logger.info(f"Writing updated AnnData to: {out_h5ad}")
    try:
        adata.write(out_h5ad)
    except Exception as e:
        logger.error(f"CRITICAL: Failed to write output .h5ad: {e}", exc_info=True)
        sys.exit(1)
if __name__ == "__main__":
    main()
