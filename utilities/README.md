# Utilities

Data format conversion, coordinate transformation, and analysis scripts.

## Data Conversion

| Script | Purpose |
|--------|---------|
| `tiff_to_zarr_cropped.py` | Convert cropped TIFF to Zarr tile format |
| `tiff_to_zarr.py` | General TIFF to Zarr conversion |
| `convert_mtx_to_h5ad.py` | Convert 10x MTX format to H5AD |
| `convert_markers_to_json.py` | Convert marker gene TSV to JSON |

## Coordinate Transformation

| Script | Purpose |
|--------|---------|
| `transform_h5_coords.py` | Transform H5 segmentation coords to full-resolution |
| `transform_h5_contours_to_global.py` | Transform contours from cropped to global coords |
| `transform_h5ad_centroids_to_cropped.py` | Add cropped centroids to AnnData |
| `transform_ground_truth_coords.py` | Transform ground truth coords for evaluation |

## Analysis

| Script | Purpose |
|--------|---------|
| `analyze_annotations.py` | Analyze annotation data and generate distribution plots |
