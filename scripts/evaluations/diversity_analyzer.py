import os
import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import entropy
from PIL import Image, ImageDraw, ImageFont
import zarr
from tqdm import tqdm
import logging
import argparse
import sys
import matplotlib.pyplot as plt
import tifffile
import h5py
from scipy.sparse import csc_matrix, diags
import json
import multiprocessing
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
PATCH_DIM = 224
WINDOW_SIZE = 8
NUM_REGIONS_TO_PLOT = 5
TOP_N_REGIONS_TO_PRINT = 20
MIN_EXPRESSION_THRESHOLD = 1.0
DEFAULT_CELL_TYPE = 'Unclassified'

def get_crop_origin(tissue_positions_path: str, scalefactors_path: str = None) -> tuple[int, int]:
    """Determine crop origin from tissue positions, adjusting for padding if scalefactors provided."""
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
            if (abs(candidate_coord[0] - selected_coord[0]) < window_size and
                abs(candidate_coord[1] - selected_coord[1]) < window_size):
                is_overlapping = True
                break
        
        if not is_overlapping:
            selected_regions.append(score_entry)
            
    logger.info(f"Selected {len(selected_regions)} non-overlapping regions.")
    return selected_regions

def map_classified_spots_to_patches(classified_spots_df, img_shape, patch_dim):
    """Maps classified spots to a grid of patches."""
    logger.info(f"Mapping {len(classified_spots_df)} classified spots to patches...")
    patch_grid_rows, patch_grid_cols = img_shape[0] // patch_dim, img_shape[1] // patch_dim
    patch_to_spot_classes = {}
    
    # Ensure required columns exist
    if 'x_coord' not in classified_spots_df.columns or 'y_coord' not in classified_spots_df.columns or 'classified_type' not in classified_spots_df.columns:
        logger.error("Classified spots DataFrame must contain 'x_coord', 'y_coord', and 'classified_type' columns.")
        sys.exit(1)

    for _, row in tqdm(classified_spots_df.iterrows(), total=len(classified_spots_df), desc="Mapping Spot Classes"):
        centroid_x = row['x_coord']
        centroid_y = row['y_coord']
        cell_type = row['classified_type']
        
        patch_row = int(centroid_y // patch_dim)
        patch_col = int(centroid_x // patch_dim)
        
        if 0 <= patch_row < patch_grid_rows and 0 <= patch_col < patch_grid_cols:
            patch_coord = (patch_row, patch_col)
            if patch_coord not in patch_to_spot_classes:
                patch_to_spot_classes[patch_coord] = []
            patch_to_spot_classes[patch_coord].append(cell_type)
            
    logger.info(f"Mapped classified spots to {len(patch_to_spot_classes)} unique patches.")
    return patch_to_spot_classes, (patch_grid_rows, patch_grid_cols)

def create_and_save_annotated_image(tiff_path, output_path, top_regions, patch_dim, window_size, downsample_target=2048):
    """Creates a downsampled version of the TIFF with top regions and ranks highlighted."""
    logger.info(f"Generating downsampled annotated image with ranked regions...")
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
        
        try:
            # Using a larger font for visibility on a large image, scaled by downsampling
            font_size = max(15, int(40 / downsample_factor))
            font = ImageFont.truetype("arial.ttf", size=font_size)
        except IOError:
            logger.warning("Arial font not found. Using default font.")
            font = ImageFont.load_default()

        # Enumerate through top_regions to get the rank
        for i, (coord, _) in enumerate(top_regions):
            r, c = coord
            
            # Convert patch grid coordinates to full-res pixel coordinates
            x0_full = c * patch_dim
            y0_full = r * patch_dim
            
            # Scale coordinates to the downsampled image
            x0_down = x0_full / downsample_factor
            y0_down = y0_full / downsample_factor
            x1_down = (c + window_size) * patch_dim / downsample_factor
            y1_down = (r + window_size) * patch_dim / downsample_factor
            
            # Draw rectangle (red to match heatmap highlights)
            draw.rectangle(
                [x0_down, y0_down, x1_down, y1_down],
                outline='cyan', 
                width=5
            )
            
            # Draw rank text just above the box, preventing it from going off-screen
            text_y_pos = y0_down - font_size - 5 if y0_down > font_size + 5 else y0_down + 5
            draw.text((x0_down + 5, text_y_pos), f"Rank {i+1}", fill="white", font=font)
        
        img_downsampled.save(output_path)
        logger.info(f"Saved downsampled annotated image to: {output_path}")

    except Exception as e:
        logger.error(f"Could not generate annotated image: {e}")
def create_and_save_gt_heatmap(scores, grid_shape, output_path, top_regions=None):
    """Creates and saves a heatmap of ground truth diversity scores, highlighting top regions."""
    logger.info(f"Generating ground truth diversity heatmap...")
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

    # Add bounding boxes for top regions
    if top_regions:
        logger.info(f"Highlighting top {len(top_regions)} regions on heatmap.")
        for (r, c), _ in top_regions:
            rect = plt.Rectangle((c - 0.5, r - 0.5), WINDOW_SIZE, WINDOW_SIZE,
                                 linewidth=2, edgecolor='cyan', facecolor='none')
            ax.add_patch(rect)

    fig.colorbar(im, ax=ax, label='Ground Truth Diversity Score', shrink=0.8)
    ax.set_title('Ground Truth Cellular Diversity Heatmap')
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")
    
    if top_regions:
        from matplotlib.lines import Line2D
        legend_elements = [Line2D([0], [0], color='cyan', lw=2, label=f'Top {len(top_regions)} Regions')]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.35, 1))
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Ground truth diversity heatmap saved to: {output_path}")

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
    fig, ax = plt.subplots(figsize=(grid_shape[1] / 10, grid_shape[0] / 10)) # Basic aspect ratio
    ax.imshow(heatmap, cmap=cmap, interpolation='nearest', origin='upper')
    ax.axis('off')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close(fig)
    logger.info(f"Clean heatmap saved to: {output_path}")
def stitch_and_save_image(coord, rank, prefix, score, patch_zarr, classified_spots_df, out_dir, dot_size=20):
    """Stitches an image, overlays classified spot locations, and saves."""
    
    # 1. Stitch the base image from patches
    canvas = np.full((WINDOW_SIZE * PATCH_DIM, WINDOW_SIZE * PATCH_DIM, 3), 200, dtype=np.uint8)
    for r_offset in range(WINDOW_SIZE):
        for c_offset in range(WINDOW_SIZE):
            patch_coord = (coord[0] + r_offset, coord[1] + c_offset)
            try:
                patch_data = patch_zarr[patch_coord[0], patch_coord[1]]
                r_pos, c_pos = r_offset * PATCH_DIM, c_offset * PATCH_DIM
                canvas[r_pos:r_pos + PATCH_DIM, c_pos:c_pos + PATCH_DIM, :] = patch_data
            except IndexError:
                logger.warning(f"Patch coordinate {patch_coord} out of bounds. Skipping.")
                continue

    # 2. Filter and transform classified spots for this specific window
    r_start, c_start = coord
    x_min_px = c_start * PATCH_DIM
    x_max_px = (c_start + WINDOW_SIZE) * PATCH_DIM
    y_min_px = r_start * PATCH_DIM
    y_max_px = (r_start + WINDOW_SIZE) * PATCH_DIM

    points_in_window_df = classified_spots_df[
        (classified_spots_df['x_coord'] >= x_min_px) & (classified_spots_df['x_coord'] < x_max_px) &
        (classified_spots_df['y_coord'] >= y_min_px) & (classified_spots_df['y_coord'] < y_max_px)
    ].copy()

    points_in_window_df['x_center_final'] = points_in_window_df['x_coord'] - x_min_px
    points_in_window_df['y_center_final'] = points_in_window_df['y_coord'] - y_min_px

    # 3. Plotting
    fig_width = canvas.shape[1] / 100
    fig_height = canvas.shape[0] / 100
    fig, ax = plt.subplots(figsize=(fig_width + 3, fig_height)) # Add space for legend
    ax.imshow(canvas)

    if not points_in_window_df.empty:
        unique_types = points_in_window_df['classified_type'].unique()
        colors = plt.cm.get_cmap('tab20', len(unique_types))
        type_to_color = {cell_type: colors(i) for i, cell_type in enumerate(unique_types)}
        
        for cell_type, color in type_to_color.items():
            type_df = points_in_window_df[points_in_window_df['classified_type'] == cell_type]
            ax.scatter(type_df['x_center_final'], type_df['y_center_final'],
                       s=dot_size, color=color, label=cell_type, alpha=0.8, edgecolors='none')

        ax.legend(title='Cell Types', bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout(rect=[0, 0, 0.85, 1])

    ax.set_aspect('equal')
    ax.set_axis_off()

    # 4. Save the final image
    filename = f"{prefix}_rank_{rank}_coord_{coord[0]}_{coord[1]}_score_{score:.4f}_overlay.png"
    output_path = os.path.join(out_dir, filename)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1, dpi=200)
    plt.close(fig)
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

def main():
    parser = argparse.ArgumentParser(description="Gene-Derived Cellular Diversity Analysis based on spot-level gene expression.")
    parser.add_argument("--h5_path", required=True, help="Path to filtered_feature_bc_matrix.h5.")
    parser.add_argument("--tissue_positions_path", required=True, help="Path to tissue_positions.parquet for spot coordinates.")
    parser.add_argument("--cropped_tiff_path", required=True, help="Path to the large cropped TIFF to get dimensions.")
    parser.add_argument("--patch_tiles_zarr", required=True, help="Path to Zarr patch tiles for visualization.")
    parser.add_argument("--output_dir", required=True, help="Directory to save all results.")
    parser.add_argument("--marker_config", required=True, help="Path to a JSON file with marker gene definitions.")
    parser.add_argument("--scalefactors_path", required=False, help="Path to scalefactors.json to calculate crop padding.")
    parser.add_argument("--num_workers", type=int, default=multiprocessing.cpu_count(), help="Number of parallel workers for spot classification.")
    parser.add_argument("--stride", type=int, default=1, help="Stride for the sliding window (default=1). Use 2 or 4 for faster computation with reduced overlap.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # --- 1. Load Data and Get Dimensions ---
    logger.info("--- Step 1: Loading Base Data ---")
    
    logger.info(f"Loading marker gene config from: {args.marker_config}")
    with open(args.marker_config, 'r') as f:
        marker_config = json.load(f)
    marker_gene_sets = marker_config.get("MARKER_GENE_SETS")
    if not marker_gene_sets:
        logger.error("Marker config must contain a 'MARKER_GENE_SETS' dictionary.")
        sys.exit(1)

    with h5py.File(args.h5_path, 'r') as f:
        matrix_group = f['matrix']
        barcodes = [b.decode('utf-8') for b in matrix_group['barcodes'][:]]
        gene_names = [name.decode('utf-8') for name in matrix_group['features']['name'][:]]
        gene_matrix = csc_matrix((matrix_group['data'][:], matrix_group['indices'][:], matrix_group['indptr'][:]), shape=matrix_group['shape'][:])

    pos_df = pd.read_parquet(args.tissue_positions_path)
    pos_df['barcode'] = pos_df['barcode'].astype(str)

    logger.info(f"Loading patch tile store for visualization and dimensions: {args.patch_tiles_zarr}")
    patch_tile_store = zarr.open(args.patch_tiles_zarr, mode='r')
    grid_shape = (patch_tile_store.shape[0], patch_tile_store.shape[1])
    img_shape = (grid_shape[0] * PATCH_DIM, grid_shape[1] * PATCH_DIM)
    logger.info(f"Standardized grid shape to {grid_shape} from Zarr store.")

    # The tiff is now just for visualization, not dimensions
    logger.info(f"Reference TIFF for visualization: {args.cropped_tiff_path}")
    # --- 2. Classify Spots by Gene Expression & Map to Patches ---
    logger.info("--- Step 2: Classifying Spots and Mapping to Patches ---")
    
    # --- Corrected Data Merging ---
    logger.info("Aligning gene expression data with spatial coordinates...")
    # Normalize gene matrix for spot-level classification
    total_counts_per_spot = np.array(gene_matrix.sum(axis=0)).flatten()
    total_counts_per_spot[total_counts_per_spot == 0] = 1
    # Corrected normalization: matrix is (genes, spots), result is (genes, spots)
    norm_matrix_by_gene = gene_matrix @ diags(1.0 / total_counts_per_spot) * 1e4
    # Transpose to get a (spots, genes) matrix for easier iteration over spots
    norm_matrix = norm_matrix_by_gene.T
    
    # Get marker gene indices
    marker_indices_map = {
        name: [i for i, gene in enumerate(gene_names) if gene in markers]
        for name, markers in marker_gene_sets.items()
    }

    # Merge positional data with barcodes
    barcode_to_coords = pos_df.set_index('barcode')[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_dict('index')
    
    # Automatically determine the crop offset from the tissue positions file
    crop_x_offset, crop_y_offset = get_crop_origin(args.tissue_positions_path, args.scalefactors_path)

    # Classify each spot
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

    patch_to_spot_classes, _ = map_classified_spots_to_patches(classified_spots_df, img_shape, PATCH_DIM)
    # --- 3. Calculate Gene-Derived Cellular Diversity Score ---
    stride = getattr(args, 'stride', 1)  # Default to 1 for backward compatibility
    logger.info(f"Calculating gene-derived diversity score for all 8x8 regions (stride={stride})...")
    gt_cellular_scores = {}
    for r_start in tqdm(range(0, grid_shape[0] - WINDOW_SIZE + 1, stride), desc="Gene-Derived Diversity Scan"):
        for c_start in range(0, grid_shape[1] - WINDOW_SIZE + 1, stride):
            window_counts = Counter()
            total_spots = 0
            for r_offset in range(WINDOW_SIZE):
                for c_offset in range(WINDOW_SIZE):
                    coord = (r_start + r_offset, c_start + c_offset)
                    if coord in patch_to_spot_classes:
                        spot_types = patch_to_spot_classes[coord]
                        window_counts.update(spot_types)
                        total_spots += len(spot_types)
            
            if total_spots > 10: # Minimum number of spots to calculate a score
                probs = np.array(list(window_counts.values())) / total_spots
                entropy_score = entropy(probs, base=2)
                gt_cellular_scores[(r_start, c_start)] = entropy_score * np.log1p(total_spots)
            else:
                gt_cellular_scores[(r_start, c_start)] = 0.0
    
    logger.info(f"Finished calculating gene-derived diversity scores.")

    # --- 4. Rank and Select Top/Bottom Regions ---
    final_ranked_scores = sorted(gt_cellular_scores.items(), key=lambda item: item[1], reverse=True)
    
    if not final_ranked_scores:
        logger.error("No regions with scores were calculated. Cannot proceed.")
        return

    logger.info("Selecting non-overlapping regions for visualization...")
    top_regions = select_non_overlapping_regions(final_ranked_scores, NUM_REGIONS_TO_PLOT, WINDOW_SIZE)
    bottom_regions = select_non_overlapping_regions(final_ranked_scores[::-1], NUM_REGIONS_TO_PLOT, WINDOW_SIZE)

    # --- 5. Generate and Save Outputs ---
    # Save heatmap with ROIs highlighted
    heatmap_path = os.path.join(args.output_dir, "gene_derived_diversity_heatmap.png")
    create_and_save_gt_heatmap(final_ranked_scores, grid_shape, heatmap_path, top_regions=top_regions)
    
    # Save the clean version of the heatmap
    clean_heatmap_path = os.path.join(args.output_dir, "gene_derived_diversity_heatmap_clean.png")
    create_and_save_clean_heatmap(final_ranked_scores, grid_shape, clean_heatmap_path, cmap='magma')

    # Generate the annotated downsampled image
    annotated_img_path = os.path.join(args.output_dir, "gene_derived_annotated_downsampled_image.png")
    create_and_save_annotated_image(
        args.cropped_tiff_path, 
        annotated_img_path, 
        top_regions, 
        PATCH_DIM, 
        WINDOW_SIZE
    )

    # Save text ranking file
    ranking_file = os.path.join(args.output_dir, "gene_derived_ranking.txt")
    with open(ranking_file, 'w') as f:
        f.write(f"Full Ranking by Gene-Derived Diversity Score (Coord, Score):\n")
        for i, ((r, c), score) in enumerate(final_ranked_scores):
            f.write(f"Rank {i+1}. Top-Left: ({r}, {c}), Score: {score:.4f}\n")

    plots_output_dir = os.path.join(args.output_dir, "gene_derived_ranked_regions")
    os.makedirs(plots_output_dir, exist_ok=True)
    
    logger.info(f"Saving stitched images for TOP {len(top_regions)} regions based on gene-derived diversity...")
    for i, (coord, score) in enumerate(top_regions):
        stitch_and_save_image(coord, i + 1, "gene_derived_top_ranked", score, patch_tile_store, classified_spots_df, plots_output_dir)

    logger.info(f"Saving stitched images for BOTTOM {len(bottom_regions)} regions based on gene-derived diversity...")
    for i, (coord, score) in enumerate(bottom_regions):
        stitch_and_save_image(coord, i + 1, "gene_derived_bottom_ranked", score, patch_tile_store, classified_spots_df, plots_output_dir)

    logger.info("Gene-derived diversity analysis complete.")

if __name__ == "__main__":
    main() 