import h5py
import pandas as pd
import numpy as np
import argparse
import sys
import os
import json

DEFAULT_SPOT_DIAMETER_FULLRES = 30

def get_crop_origin(tissue_positions_path: str, scalefactors_path: str | None) -> tuple[int, int]:
    """
    Determines the crop origin (top-left corner) from the tissue_positions.parquet file,
    accounting for padding used in the original crop script.
    """
    print(f"Reading tissue positions from: {tissue_positions_path}")
    pos_df = pd.read_parquet(tissue_positions_path)
    on_tissue_spots = pos_df[pos_df['in_tissue'] == 1]
    if on_tissue_spots.empty:
        print("No 'in_tissue' spots found; using all spots to determine origin.")
        on_tissue_spots = pos_df
    
    if on_tissue_spots.empty:
        print("Could not determine crop origin, tissue positions file might be empty.")
        sys.exit(1)

    # --- Load scalefactors for padding, mirroring the crop script ---
    spot_diameter_fullres = DEFAULT_SPOT_DIAMETER_FULLRES
    if scalefactors_path and os.path.exists(scalefactors_path):
        try:
            with open(scalefactors_path) as f:
                sf = json.load(f)
                spot_diameter_fullres = sf.get("spot_diameter_fullres", DEFAULT_SPOT_DIAMETER_FULLRES)
            print(f"Loaded scalefactors. Using spot_diameter_fullres for padding = {spot_diameter_fullres}")
        except Exception as e:
            print(f"Warning: Could not load or parse {scalefactors_path}: {e}. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")
    elif scalefactors_path:
        print(f"Warning: Scalefactors file {scalefactors_path} provided but not found. Using default padding.")
    else:
        print(f"Info: Scalefactors file not provided. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")

    padding_px = int(spot_diameter_fullres)
        
    x0_spots = on_tissue_spots['pxl_col_in_fullres'].min()
    y0_spots = on_tissue_spots['pxl_row_in_fullres'].min()
    
    x_offset = max(0, x0_spots - padding_px)
    y_offset = max(0, y0_spots - padding_px)

    print(f"Determined crop origin (x_offset, y_offset) = ({x_offset}, {y_offset})")
    return int(x_offset), int(y_offset)

def main():
    parser = argparse.ArgumentParser(description="Transform H5 segmentation coordinates to full-resolution and save as CSV.")
    parser.add_argument("h5_path", type=str, help="Path to the H5 file with segmentation data.")
    parser.add_argument("parquet_path", type=str, help="Path to the tissue_positions.parquet file.")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional path to the scalefactors_json.json file for padding.")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save the output CSV files.")
    args = parser.parse_args()

    # Get offsets
    x_offset, y_offset = get_crop_origin(args.parquet_path, args.scalefactors_path)

    # Read H5 data
    print(f"Reading H5 data from: {args.h5_path}")
    with h5py.File(args.h5_path, 'r') as f:
        centroids = f['SegmentationNode/centroids'][:]
        contours = f['SegmentationNode/contours'][:]

    # Apply offsets
    print("Applying offsets to centroids and contours...")
    scaled_centroids = centroids + np.array([x_offset, y_offset])
    scaled_contours = contours + np.array([x_offset, y_offset])
    
    # --- Process and save centroids ---
    print("Processing and saving scaled centroids...")
    num_centroids = scaled_centroids.shape[0]
    centroid_df = pd.DataFrame({
        'object_id': range(num_centroids),
        'centroid_x': scaled_centroids[:, 0],
        'centroid_y': scaled_centroids[:, 1]
    })
    centroid_output_path = os.path.join(args.output_dir, 'scaled_centroids.csv')
    centroid_df.to_csv(centroid_output_path, index=False)
    print(f"Saved scaled centroids to {centroid_output_path}")

    # --- Process and save contours ---
    print("Processing and saving scaled contours...")
    num_objects, num_points, _ = scaled_contours.shape
    
    # Create object_id and point_id arrays
    object_ids = np.repeat(np.arange(num_objects), num_points)
    point_ids = np.tile(np.arange(num_points), num_objects)
    
    # Reshape contours for DataFrame
    reshaped_contours = scaled_contours.reshape(-1, 2)
    
    contour_df = pd.DataFrame({
        'object_id': object_ids,
        'point_id': point_ids,
        'contour_x': reshaped_contours[:, 0],
        'contour_y': reshaped_contours[:, 1]
    })

    contour_output_path = os.path.join(args.output_dir, 'scaled_contours.csv')
    contour_df.to_csv(contour_output_path, index=False)
    print(f"Saved scaled contours to {contour_output_path}")

    print("\nProcessing complete.")

if __name__ == "__main__":
    main() 