import os
import sys
import json
import h5py
import numpy as np
import pandas as pd
import tifffile
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

DEFAULT_SPOT_DIAMETER_FULLRES = 30
def expand_path(path: str) -> str:
    """Expands user directory and resolves to absolute path."""
    return os.path.abspath(os.path.expanduser(path))
def get_crop_origin(wsi_path: str, tissue_positions_path: str, scalefactors_path: str | None) -> tuple[int, int]:
    """
    Calculates and returns the (x0_final, y0_final) coordinates of the cropped image's top-left corner
    relative to the original WSI.
    Logic mirrors scripts/ground_truth/transform_ground_truth_coords.py.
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

    logger.info(f"Final crop origin (x0_final, y0_final): ({x0_final}, {y0_final}) relative to original WSI.")
    return x0_final, y0_final
def copy_file_tree(fin: h5py.File, fout: h5py.File) -> None:
    """Copy all root-level groups/datasets from fin to fout."""
    for name in fin.keys():
        fin.copy(fin[name], fout, name=name)
def add_global_contours(
    in_h5_path: str,
    out_h5_path: str,
    origin_x: int,
    origin_y: int,
) -> None:
    """
    Copy the source HDF5 to a new file and add global-space datasets under SegmentationNode:
      - 'contours_global' (N, M, 2)
      - 'centroids_global' (N, 2)
    where x := x + origin_x, y := y + origin_y.
    """
    logger.info(f"Opening input HDF5: {in_h5_path}")
    try:
        with h5py.File(in_h5_path, 'r') as fin, h5py.File(out_h5_path, 'w') as fout:
            logger.info("Copying source HDF5 structure to output...")
            copy_file_tree(fin, fout)

            # Read and transform
            logger.info("Reading SegmentationNode/contours and centroids...")
            contours_ds = fin['SegmentationNode/contours']
            centroids_ds = fin['SegmentationNode/centroids']

            # Use int64 for safe addition, then cast back to original dtype
            contours = contours_ds[...].astype(np.int64)
            centroids = centroids_ds[...].astype(np.int64)

            logger.info(f"Transforming to global coordinates with origin=({origin_x}, {origin_y})...")
            contours[..., 0] += int(origin_x)
            contours[..., 1] += int(origin_y)
            centroids[:, 0] += int(origin_x)
            centroids[:, 1] += int(origin_y)

            seg_grp = fout.require_group('SegmentationNode')

            # Create (or replace) global datasets
            if 'contours_global' in seg_grp:
                del seg_grp['contours_global']
            seg_grp.create_dataset(
                'contours_global', data=contours.astype(np.int32), dtype='i4', compression='gzip'
            )

            if 'centroids_global' in seg_grp:
                del seg_grp['centroids_global']
            seg_grp.create_dataset(
                'centroids_global', data=centroids.astype(np.int32), dtype='i4', compression='gzip'
            )

            logger.info(f"Wrote global datasets to: {out_h5_path}")
    except FileNotFoundError:
        logger.error(f"CRITICAL: Input HDF5 not found: {in_h5_path}")
        sys.exit(1)
    except KeyError as e:
        logger.error(f"CRITICAL: Expected dataset missing in input HDF5: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"CRITICAL: Error writing output HDF5: {e}", exc_info=True)
        sys.exit(1)
def main():
    parser = argparse.ArgumentParser(description="Transform HDF5 SegmentationNode contours from cropped to global coordinates.")
    parser.add_argument("--in_h5_path", type=str, required=True, help="Path to input HDF5 (with SegmentationNode/contours).")
    parser.add_argument("--out_h5_path", type=str, required=True, help="Path to write output HDF5 with *_global datasets.")
    parser.add_argument("--wsi_path", type=str, required=True, help="Path to the original WSI TIFF file.")
    parser.add_argument("--tissue_positions_path", type=str, required=True, help="Path to tissue_positions.parquet.")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional path to scalefactors JSON.")

    args = parser.parse_args()

    in_h5_abs = expand_path(args.in_h5_path)
    out_h5_abs = expand_path(args.out_h5_path)
    wsi_path_abs = expand_path(args.wsi_path)
    tissue_positions_path_abs = expand_path(args.tissue_positions_path)
    scalefactors_path_abs = expand_path(args.scalefactors_path) if args.scalefactors_path else None

    # 1) Compute crop origin
    origin_x, origin_y = get_crop_origin(wsi_path_abs, tissue_positions_path_abs, scalefactors_path_abs)

    # 2) Add global datasets to a copied HDF5
    os.makedirs(os.path.dirname(out_h5_abs), exist_ok=True)
    add_global_contours(in_h5_abs, out_h5_abs, origin_x, origin_y)
if __name__ == "__main__":
    main()
