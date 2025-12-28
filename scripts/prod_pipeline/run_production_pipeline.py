import os
import sys
import argparse
import subprocess
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

def run_command(command: list[str], step_name: str):
    """Runs a command, logs output, and exits on failure."""
    logger.info(f"--- Starting: {step_name} ---")
    logger.info(f"Executing command: {' '.join(command)}")
    try:
        process = subprocess.run(
            command,
            check=True,
            text=True,
            stdout=sys.stdout,
            stderr=sys.stderr
        )
        logger.info(f"--- Finished: {step_name} ---")
        return process
    except subprocess.CalledProcessError as e:
        logger.error(f"--- FAILED: {step_name} ---")
        logger.error(f"Command failed with exit code {e.returncode}")
        sys.exit(1)
    except FileNotFoundError:
        logger.error(f"--- FAILED: {step_name} ---")
        logger.error(f"Command not found: {command[0]}. Ensure it is in the system's PATH.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Run the full production image analysis pipeline, from a cropped TIFF to diversity analysis.")
    parser.add_argument("--input_tiff", required=True, help="Path to the input cropped TIFF file.")
    parser.add_argument("--output_dir_base", default="./outputs", help="Base directory where all output subdirectories will be created.")
    parser.add_argument("--scoring_method", type=str, default="convexhull", choices=["convexhull", "shannon", "pca_avg_dist"], help="Diversity scoring method for the analysis step.")
    parser.add_argument("--shannon_bins", type=int, default=16, help="Number of bins per dimension for UMAP-based Shannon entropy calculation (if used).")
    parser.add_argument("--pca_dims_dist", type=int, default=50, help="Number of PCA dimensions for the 'pca_avg_dist' scoring method.")
    parser.add_argument("--use_tissue_mask", action=argparse.BooleanOptionalAction, default=True, help="Enable tissue masking to pre-filter background tiles before embedding generation.")
    parser.add_argument("--use_pca_for_shannon", action="store_true", help="[Warning: Experimental] Use the flawed PCA+histogramdd method for Shannon entropy instead of the default UMAP-based 2D Shannon.")
    
    args = parser.parse_args()

    # --- 1. Setup Directories and Paths ---
    logger.info("Setting up output directories and file paths...")
    
    # Create a unique, timestamped output directory for this run
    tiff_basename = os.path.splitext(os.path.basename(args.input_tiff))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(args.output_dir_base, f"{tiff_basename}_{timestamp}")
    
    # Define subdirectories for clarity
    tiling_output_dir = os.path.join(run_output_dir, "1_tiled_zarr")
    embedding_output_dir = os.path.join(run_output_dir, "2_embeddings_raw")
    filtered_output_dir = os.path.join(run_output_dir, "3_embeddings_filtered")
    analysis_output_dir = os.path.join(run_output_dir, f"4_diversity_analysis_{args.scoring_method}")
    
    # Create all directories
    for path in [run_output_dir, tiling_output_dir, embedding_output_dir, filtered_output_dir, analysis_output_dir]:
        os.makedirs(path, exist_ok=True)
        logger.info(f"Created directory: {path}")

    # Define all file paths used in the pipeline
    tiled_zarr_path = os.path.join(tiling_output_dir, f"{tiff_basename}_tiles.zarr")
    grid_visualization_path = os.path.join(tiling_output_dir, f"{tiff_basename}_grid_visualization.png")
    mask_visualization_path = os.path.join(tiling_output_dir, f"{tiff_basename}_tissue_mask.png")
    
    raw_embeddings_path = os.path.join(embedding_output_dir, "modal_embeddings.zarr")
    raw_coords_path = os.path.join(embedding_output_dir, "modal_embedding_coords.zarr")
    umap_plot_path = os.path.join(embedding_output_dir, "raw_embeddings_umap.png")

    filtered_embeddings_path = os.path.join(filtered_output_dir, "advanced_filtered_embeddings.zarr")
    filtered_coords_path = os.path.join(filtered_output_dir, "advanced_filtered_coords.zarr")

    ranking_file_path = os.path.join(analysis_output_dir, f"ranked_subregions_{args.scoring_method}.txt")
    diversity_plots_dir = os.path.join(analysis_output_dir, "diversity_plots")
    # --- 2. Step 1: Tile the Pre-cropped TIFF ---
    tile_command = [
        "python", "scripts/prod_pipeline/tiff_to_zarr_tile_only.py",
        "--input_tiff_path", args.input_tiff,
        "--output_zarr_dir", tiling_output_dir, # Zarr store created inside this dir
        "--output_zarr_name", f"{tiff_basename}_tiles",
        "--output_grid_image_path", grid_visualization_path
    ]
    if args.use_tissue_mask:
        tile_command.append("--use_tissue_mask")
        tile_command.extend(["--save_mask_path", mask_visualization_path])

    run_command(tile_command, "Tiling Pre-cropped TIFF")
    
    # --- 3. Step 2: Generate Raw Embeddings with Modal ---
    # Note: This step requires Modal to be configured on the executing machine.
    modal_command = [
        "modal", "run", "scripts/prod_pipeline/modal_process_patches.py",
        "--tile-zarr-path", tiled_zarr_path,
        "--embeddings-zarr-path", raw_embeddings_path,
        "--embedding-coords-zarr-path", raw_coords_path,
        "--plot-output-path", umap_plot_path,
        "--processing-batch-size-generator", "16",
        "--batch-size-musk-inference", "4",
        "--max-total-patches-to-process", "-1"
    ]
    run_command(modal_command, "Generating Raw Embeddings via Modal")

    # --- 4. Step 3: Filter Uninformative Patches ---
    filter_command = [
        "python", "scripts/prod_pipeline/filter_patch_embeddings_advanced.py",
        "--raw_embeddings_path", raw_embeddings_path,
        "--coords_path", raw_coords_path,
        "--patch_tiles_path", tiled_zarr_path,
        "--output_filtered_embeddings_path", filtered_embeddings_path,
        "--output_filtered_coords_path", filtered_coords_path
    ]
    run_command(filter_command, "Filtering Uninformative Patches")

    sys.exit(0)

    # --- 5. Step 4: Analyze Diversity of Filtered Data ---
    analysis_command = [
        "python", "scripts/prod_pipeline/analyze_patch_diversity_on_advanced_filtered.py",
        "--embeddings_path", filtered_embeddings_path,
        "--coords_path", filtered_coords_path,
        "--patch_tiles_path", tiled_zarr_path,
        "--output_ranking_file", ranking_file_path,
        "--plots_output_dir", diversity_plots_dir,
        "--scoring_method", args.scoring_method,
        "--shannon_bins", str(args.shannon_bins)
    ]
    if args.scoring_method == "shannon" and args.use_pca_for_shannon:
        # Note: This enables the experimental, and likely flawed, high-dimensional PCA shannon method.
        analysis_command.extend(["--use_pca_for_shannon", "True", "--pca_dims", "10", "--bins_per_dim", "5"])
    elif args.scoring_method == "pca_avg_dist":
        analysis_command.extend(["--pca_dims_dist", str(args.pca_dims_dist)])

    run_command(analysis_command, "Analyzing Patch Diversity")

    logger.info("🎉 Production pipeline completed successfully! 🎉")
    logger.info(f"All outputs saved in: {run_output_dir}")

if __name__ == "__main__":
    main() 