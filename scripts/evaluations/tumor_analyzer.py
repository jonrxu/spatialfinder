import os
import numpy as np
import pandas as pd
from collections import Counter
from PIL import Image, ImageDraw
import zarr
from tqdm import tqdm
import logging
import argparse
import sys
import matplotlib.pyplot as plt
import tifffile
import h5py
from scipy.sparse import csc_matrix, diags
import multiprocessing
from collections import Counter
import json
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PATCH_DIM = 224
WINDOW_SIZE = 8
NUM_REGIONS_TO_PLOT = 5
TOP_N_REGIONS_TO_PRINT = 20
MIN_EXPRESSION_THRESHOLD = 1.0
DEFAULT_CELL_TYPE = 'Unclassified'

def get_crop_origin(tissue_positions_path: str, scalefactors_path: str = None) -> tuple[int, int]:
    """
    Determines the crop origin, adjusting for padding based on scalefactors.
    If scalefactors are provided, it subtracts the spot diameter padding.
    Otherwise, it determines the origin from the raw tissue positions.
    """
    logger.info("Automatically determining crop origin...")
    pos_df = pd.read_parquet(tissue_positions_path)
    on_tissue_spots = pos_df[pos_df['in_tissue'] == 1]
    if on_tissue_spots.empty:
        logger.warning("No 'in_tissue' spots found; using all spots to determine origin.")
        on_tissue_spots = pos_df
    
    if on_tissue_spots.empty:
        logger.error("Could not determine crop origin, tissue positions file might be empty.")
        sys.exit(1)
        
    x_min_fullres = on_tissue_spots['pxl_col_in_fullres'].min()
    y_min_fullres = on_tissue_spots['pxl_row_in_fullres'].min()

    if scalefactors_path and os.path.exists(scalefactors_path):
        logger.info(f"Loading scalefactors from {scalefactors_path} to adjust for padding.")
        with open(scalefactors_path, 'r') as f:
            scalefactors = json.load(f)
        
        # Use the precise spot diameter to calculate the padding that was added during cropping
        spot_diameter = scalefactors.get('spot_diameter_fullres')
        if spot_diameter is None:
            logger.error("'spot_diameter_fullres' not found in scalefactors JSON. Cannot calculate padding.")
            sys.exit(1)
            
        padding = int(spot_diameter)
        x_offset = x_min_fullres - padding
        y_offset = y_min_fullres - padding
        logger.info(f"Calculated padding: {padding}. Adjusted origin (x_offset, y_offset) = ({x_offset}, {y_offset})")

    else:
        logger.warning("Scalefactors file not provided or not found. Using raw minimum coordinates as origin.")
        x_offset = x_min_fullres
        y_offset = y_min_fullres
        logger.info(f"Determined crop origin (x_offset, y_offset) = ({x_offset}, {y_offset})")

    return int(x_offset), int(y_offset)

def select_non_overlapping_regions(sorted_scores, num_to_select, window_size):
    """Selects a list of regions ensuring they do not overlap."""
    selected_regions = []
    if not sorted_scores: return selected_regions
    logger.info(f"Selecting up to {num_to_select} non-overlapping regions...")
    for score_entry in sorted_scores:
        if len(selected_regions) >= num_to_select: break
        candidate_coord = score_entry[0]
        is_overlapping = False
        for selected_entry in selected_regions:
            selected_coord = selected_entry[0]
            if (abs(candidate_coord[0] - selected_coord[0]) < window_size and
                abs(candidate_coord[1] - selected_coord[1]) < window_size):
                is_overlapping = True
                break
        if not is_overlapping: selected_regions.append(score_entry)
    logger.info(f"Selected {len(selected_regions)} non-overlapping regions.")
    return selected_regions

def get_marker_gene_indices(gene_names, markers):
    """
    Finds the indices of specified marker genes.
    """
    logger.info(f"Identifying indices for {len(markers)} marker genes...")
    marker_indices = [i for i, gene in enumerate(gene_names) if gene in markers]
    found_markers = [gene_names[i] for i in marker_indices]
    logger.info(f"Found {len(found_markers)} of {len(markers)} marker genes: {found_markers}")
    if not marker_indices and markers:
        logger.error("No marker genes were found in the dataset. Cannot calculate tumor score.")
        sys.exit(1)
    return marker_indices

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

def process_spot_batch(barcodes_batch, norm_matrix_batch, marker_indices_map, barcode_to_coords, crop_x_offset, crop_y_offset, img_shape):
    """Processes a batch of spots for classification."""
    results = []
    for i, bc_str in enumerate(barcodes_batch):
        spot_expr = norm_matrix_batch[i, :]
        
        scores = {
            cell_type: spot_expr[:, indices].mean() if indices else 0
            for cell_type, indices in marker_indices_map.items()
        }

        classified_type = max(scores, key=scores.get) if scores and max(scores.values()) > MIN_EXPRESSION_THRESHOLD else DEFAULT_CELL_TYPE
        
        coords = barcode_to_coords.get(bc_str)
        if coords:
            local_x = coords['pxl_col_in_fullres'] - crop_x_offset
            local_y = coords['pxl_row_in_fullres'] - crop_y_offset
            if 0 <= local_x < img_shape[1] and 0 <= local_y < img_shape[0]:
                results.append({
                    'x_coord': local_x, 'y_coord': local_y,
                    'classified_type': classified_type, 'barcode': bc_str
                })
    return results

def create_and_save_heatmap(scores, grid_shape, output_path, top_regions=None, score_type="Combined"):
    """Creates and saves a heatmap of diversity scores."""
    logger.info(f"Generating heatmap for {score_type}...")
    heatmap = np.full(grid_shape, np.nan, dtype=float)
    for (r, c), score in scores:
        center_r, center_c = r + WINDOW_SIZE // 2, c + WINDOW_SIZE // 2
        if 0 <= center_r < grid_shape[0] and 0 <= center_c < grid_shape[1]:
            heatmap[center_r, center_c] = score
    if np.all(np.isnan(heatmap)):
        logger.warning("Heatmap is empty, skipping generation.")
        return
    plt.switch_backend('Agg')
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(heatmap, cmap='magma', interpolation='nearest', origin='upper')
    if top_regions:
        for (r, c), _ in top_regions:
            rect = plt.Rectangle((c - 0.5, r - 0.5), WINDOW_SIZE, WINDOW_SIZE, linewidth=2, edgecolor='cyan', facecolor='none')
            ax.add_patch(rect)
    fig.colorbar(im, ax=ax, label=f'{score_type} Score', shrink=0.8)
    ax.set_title(f'Heatmap of {score_type}')
    if top_regions:
        from matplotlib.lines import Line2D
        legend_elements = [Line2D([0], [0], color='cyan', lw=2, label=f'Top {len(top_regions)} Regions')]
        ax.legend(handles=legend_elements, loc='upper right')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Heatmap for {score_type} saved to: {output_path}")

def create_and_save_annotated_image(tiff_path, output_path, top_regions, patch_dim, window_size, downsample_target=2048):
    """Creates a downsampled version of the TIFF with top regions highlighted."""
    logger.info(f"Generating downsampled annotated image...")
    try:
        with tifffile.TiffFile(tiff_path) as tif:
            original_shape = tif.pages[0].shape
            
            max_dim = max(original_shape)
            downsample_factor = max_dim / downsample_target if max_dim > downsample_target else 1
            
            image_full = tif.pages[0].asarray()
            
            if downsample_factor > 1:
                new_width = int(original_shape[1] / downsample_factor)
                new_height = int(original_shape[0] / downsample_factor)
                img_pil = Image.fromarray(image_full)
                img_downsampled = img_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)
            else:
                img_downsampled = Image.fromarray(image_full)

        if img_downsampled.mode != 'RGB':
            img_downsampled = img_downsampled.convert('RGB')
            
        draw = ImageDraw.Draw(img_downsampled)

        for (r, c), _ in top_regions:
            x0_full = c * patch_dim
            y0_full = r * patch_dim
            
            x0_down = x0_full / downsample_factor
            y0_down = y0_full / downsample_factor
            x1_down = (c + window_size) * patch_dim / downsample_factor
            y1_down = (r + window_size) * patch_dim / downsample_factor
            
            draw.rectangle(
                [x0_down, y0_down, x1_down, y1_down],
                outline='cyan', 
                width=5
            )
        
        img_downsampled.save(output_path)
        logger.info(f"Saved downsampled annotated image to: {output_path}")

    except Exception as e:
        logger.error(f"Could not generate annotated image: {e}")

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
def process_patch_batch(patch_coords_batch, patch_to_spot_indices, norm_matrix, marker_indices, immune_gene_indices, hvg_indices):
    """Processes a batch of patches to aggregate gene data."""
    batch_data = {}
    for patch_coord in patch_coords_batch:
        spot_indices = patch_to_spot_indices.get(patch_coord)
        if not spot_indices: continue

        patch_norm_matrix = norm_matrix[:, spot_indices]
        
        marker_expr = np.array(patch_norm_matrix[marker_indices, :].mean(axis=0)).flatten()
        tumor_score_gene = np.mean(marker_expr)
        
        hvg_expr = patch_norm_matrix[hvg_indices, :].toarray()
        chaos_score_gene = np.sum(np.var(hvg_expr, axis=1))

        immune_activity_score = 0.0
        if immune_gene_indices:
            immune_expr = np.array(patch_norm_matrix[immune_gene_indices, :].mean(axis=0)).flatten()
            immune_activity_score = np.mean(immune_expr)

        batch_data[patch_coord] = {
            'tumor_gene_score': tumor_score_gene,
            'chaos_gene_score': chaos_score_gene,
            'spot_count': len(spot_indices),
            'immune_activity_score': immune_activity_score
        }
    return batch_data

def main():
    parser = argparse.ArgumentParser(description="Fast Gene-based Ground Truth Analyzer using patch-level aggregation.")
    # Inputs
    parser.add_argument("--h5_path", required=True, help="Path to filtered_feature_bc_matrix.h5.")
    parser.add_argument("--cropped_tiff_path", required=True, help="Path to the large cropped TIFF file.")
    parser.add_argument("--tissue_positions_path", required=True, help="Path to tissue_positions.parquet.")
    parser.add_argument("--patch_tiles_zarr", required=True, help="Path to Zarr patch tiles for visualization.")
    parser.add_argument("--output_dir", required=True, help="Directory to save all analysis results.")
    parser.add_argument("--marker_config", required=True, help="Path to a JSON file with marker gene definitions.")
    parser.add_argument("--scalefactors_path", required=False, help="Path to scalefactors.json to calculate crop padding.")
    # Parameters
    parser.add_argument("--num_hvg", type=int, default=3000, help="Number of highly variable genes for heterogeneity analysis.")
    parser.add_argument("--min_tumor_score_quantile", type=float, default=0.5, help="Quantile for the tumor score to establish the gate.")
    parser.add_argument("--num_workers", type=int, default=multiprocessing.cpu_count(), help="Number of parallel workers for patch data aggregation.")
    parser.add_argument("--tumor_cell_type_key", type=str, default="Tumor", help="Keyword to identify tumor-related cell types in MARKER_GENE_SETS (e.g., 'Tumor' will match 'Tumor_LUAD').")
    parser.add_argument("--stride", type=int, default=1, help="Stride for the sliding window (default=1). Use 2 or 4 for faster computation with reduced overlap.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- 1. Load Base Data ---
    logger.info("--- Step 1: Loading Base Data ---")
    logger.info(f"Loading marker gene config from: {args.marker_config}")
    with open(args.marker_config, 'r') as f:
        marker_config = json.load(f)
    
    marker_gene_sets = marker_config.get("MARKER_GENE_SETS")
    if not marker_gene_sets:
        logger.error("Marker config must contain a 'MARKER_GENE_SETS' dictionary.")
        sys.exit(1)
        
    # Find all tumor-related cell types from the config
    tumor_cell_type_names = [name for name in marker_gene_sets if args.tumor_cell_type_key in name]
    if not tumor_cell_type_names:
        logger.error(f"No cell types found containing keyword '{args.tumor_cell_type_key}' in MARKER_GENE_SETS.")
        sys.exit(1)
    logger.info(f"Identified tumor cell types based on keyword '{args.tumor_cell_type_key}': {tumor_cell_type_names}")

    with h5py.File(args.h5_path, 'r') as f:
        matrix_group = f['matrix']
        barcodes = [b.decode('utf-8') for b in matrix_group['barcodes'][:]]
        gene_names = [name.decode('utf-8') for name in matrix_group['features']['name'][:]]
        gene_matrix = csc_matrix((matrix_group['data'][:], matrix_group['indices'][:], matrix_group['indptr'][:]), shape=matrix_group['shape'][:])
    
    logger.info(f"Loading patch tile store for dimensions: {args.patch_tiles_zarr}")
    patch_tile_store = zarr.open(args.patch_tiles_zarr, mode='r')
    grid_rows, grid_cols = patch_tile_store.shape[0], patch_tile_store.shape[1]
    img_shape = (grid_rows * PATCH_DIM, grid_cols * PATCH_DIM)
    logger.info(f"Standardized grid shape to ({grid_rows}, {grid_cols}) from Zarr store.")
    # --- 2. Map Spots to Patches and Aggregate Gene Expression ---
    logger.info("--- Step 2: Mapping Spots to Patches and Aggregating Gene Expression ---")
    
    # --- Corrected Data Merging ---
    logger.info("Aligning gene expression data with spatial coordinates...")
    # Normalize gene matrix for spot-level classification
    total_counts_per_spot = np.array(gene_matrix.sum(axis=0)).flatten()
    total_counts_per_spot[total_counts_per_spot == 0] = 1
    # Corrected normalization: matrix is (genes, spots), result is (genes, spots)
    norm_matrix_by_gene = gene_matrix @ diags(1.0 / total_counts_per_spot) * 1e4
    # Transpose to get a (spots, genes) matrix for easier iteration over spots
    norm_matrix = norm_matrix_by_gene.T
    
    # Get marker gene indices for all cell types
    marker_indices_map = {
        name: [i for i, gene in enumerate(gene_names) if gene in markers]
        for name, markers in marker_gene_sets.items()
    }

    # Automatically determine the crop offset
    crop_x_offset, crop_y_offset = get_crop_origin(args.tissue_positions_path, args.scalefactors_path)

    pos_df = pd.read_parquet(args.tissue_positions_path)
    pos_df['barcode'] = pos_df['barcode'].astype(str)
    barcode_to_coords = pos_df.set_index('barcode')[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_dict('index')

    # Classify each spot in parallel
    classification_results = []
    
    num_spots = len(barcodes)
    batch_size = int(np.ceil(num_spots / args.num_workers))
    barcode_batches = [barcodes[i:i + batch_size] for i in range(0, num_spots, batch_size)]
    matrix_batches = [norm_matrix[i:i + batch_size, :] for i in range(0, num_spots, batch_size)]
    
    pool_args = [
        (
            barcode_batches[i],
            matrix_batches[i],
            marker_indices_map,
            barcode_to_coords,
            crop_x_offset,
            crop_y_offset,
            img_shape
        ) for i in range(len(barcode_batches))
    ]

    logger.info(f"Classifying {num_spots} spots in {len(barcode_batches)} batches using {args.num_workers} workers...")
    with multiprocessing.Pool(processes=args.num_workers) as pool:
        batch_results = pool.starmap(process_spot_batch, pool_args)

    for res in batch_results:
        classification_results.extend(res)

    classified_spots_df = pd.DataFrame(classification_results)
    
    if classified_spots_df.empty:
        logger.error("Spot classification resulted in an empty DataFrame. Check data and parameters.")
        sys.exit(1)

    # Map classified spots to patches and count tumor cells
    patch_to_tumor_cell_counts = {}
    for _, row in tqdm(classified_spots_df.iterrows(), total=len(classified_spots_df), desc="Counting tumor cells per patch"):
        if row['classified_type'] in tumor_cell_type_names:
            patch_row = int(row['y_coord'] // PATCH_DIM)
            patch_col = int(row['x_coord'] // PATCH_DIM)
            patch_coord = (patch_row, patch_col)
            patch_to_tumor_cell_counts[patch_coord] = patch_to_tumor_cell_counts.get(patch_coord, 0) + 1
    
    logger.info(f"Finished mapping classified spots and counting tumor cells to {len(patch_to_tumor_cell_counts)} unique patches.")

    # --- 4. Calculate Final Window Scores (Based on Tumor Cell Count) ---
    stride = getattr(args, 'stride', 1)  # Default to 1 for backward compatibility
    logger.info(f"--- Step 4: Calculating Final Window Scores (Based on Tumor Cell Count, stride={stride}) ---")
    window_scores = {}
    all_window_coords = [(r, c) for r in range(0, grid_rows - WINDOW_SIZE + 1, stride) for c in range(0, grid_cols - WINDOW_SIZE + 1, stride)]

    for r_start, c_start in tqdm(all_window_coords, desc="Calculating window tumor cell counts"):
        window_coord = (r_start, c_start)
        
        total_tumor_cells_in_window = 0

        for r_off in range(WINDOW_SIZE):
            for c_off in range(WINDOW_SIZE):
                patch_coord = (r_start + r_off, c_start + c_off)
                
                # Accumulate tumor cell counts from patches within the window
                total_tumor_cells_in_window += patch_to_tumor_cell_counts.get(patch_coord, 0)

        # The primary score for the window is simply the total number of tumor cells found
        # Optionally, apply a log transformation to smooth the score distribution
        tumor_cell_count_score = total_tumor_cells_in_window
        
        window_scores[window_coord] = {
            'tumor_cell_count': tumor_cell_count_score
        }

    # --- 5. Ranking ---
    logger.info("--- Step 5: Ranking --- (Based on Tumor Cell Count)")
    
    # All windows with any spots are now candidates for ranking
    candidate_windows = set(window_scores.keys())
    
    if not candidate_windows:
        logger.error("No windows found with tumor cells. Exiting.")
        sys.exit(1)
        
    # Filter and rank by new scores
    tumor_count_scores = {c: s['tumor_cell_count'] for c, s in window_scores.items() if c in candidate_windows}
    ranked_tumor_count = sorted(tumor_count_scores.items(), key=lambda item: item[1], reverse=True)

    # --- 6. Generate Outputs ---
    logger.info("--- Step 6: Generating Outputs --- (Based on Tumor Cell Count)")
    patch_tile_store = zarr.open(args.patch_tiles_zarr, mode='r')

    # Tumor Cell Count outputs
    output_tumor_count_dir = os.path.join(args.output_dir, "ranked_by_tumor_cell_count")
    os.makedirs(output_tumor_count_dir, exist_ok=True)
    top_tumor_count = select_non_overlapping_regions(ranked_tumor_count, NUM_REGIONS_TO_PLOT, WINDOW_SIZE)
    heatmap_path = os.path.join(output_tumor_count_dir, "heatmap.png")
    create_and_save_heatmap(ranked_tumor_count, (grid_rows, grid_cols), heatmap_path, top_regions=top_tumor_count, score_type="Tumor Cell Count Score")
    
    # Save the clean version
    clean_heatmap_path = os.path.join(output_tumor_count_dir, "heatmap_clean.png")
    create_and_save_clean_heatmap(ranked_tumor_count, (grid_rows, grid_cols), clean_heatmap_path, cmap='magma')

    with open(os.path.join(output_tumor_count_dir, "ranking.txt"), 'w') as f:
        f.write(f"Full ranking by Tumor Cell Count Score\n")
        for i, (coord, score) in enumerate(ranked_tumor_count):
            f.write(f"Rank {i+1}. Coord: {coord}, Score: {score:.4f}\n")
    for i, (coord, score) in enumerate(top_tumor_count):
        stitch_and_save_image(coord, i + 1, "tumor_cell_count_top", score, patch_tile_store, output_tumor_count_dir)

    logger.info("Robust gene and cell-type informed ground truth analysis complete.")

if __name__ == "__main__":
    main() 