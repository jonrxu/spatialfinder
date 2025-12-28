import os
import json
import zarr
import numpy as np
from tifffile import TiffFile
from PIL import Image, ImageDraw
import pandas as pd
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Supported WSI extensions by tifffile (common examples)
# tifffile can handle various TIFF-like formats, including .svs, .btf (often a BigTIFF)
SUPPORTED_WSI_EXTENSIONS = [".tif", ".tiff", ".svs", ".btf"]

DEFAULT_TILE_SIZE = 224
DEFAULT_PAD_COLOR = 255  # white
DEFAULT_SPOT_DIAMETER_FALLBACK = 30 # Fallback if scalefactors_json.json is missing or lacks the value

def main(args):
    logger.info(f"Starting WSI processing and Zarr tiling for: {args.wsi_path}")
    logger.info(f"Tissue positions: {args.tissue_positions_path}")
    logger.info(f"Scalefactors JSON: {args.scalefactors_path if args.scalefactors_path else 'Not provided'}")
    logger.info(f"Output Zarr directory: {args.output_zarr_dir}")
    logger.info(f"Output Zarr name: {args.output_zarr_name}")
    logger.info(f"Tile size: {args.tile_size}")

    os.makedirs(args.output_zarr_dir, exist_ok=True)

    wsi_basename = os.path.splitext(os.path.basename(args.wsi_path))[0]
    final_zarr_path = os.path.join(args.output_zarr_dir, args.output_zarr_name + ".zarr")
    debug_image_output_path = os.path.join(args.output_zarr_dir, f"{wsi_basename}_crop_visualization.png")
    # Optional: save the intermediate cropped image (e.g., for StarDist input)
    intermediate_cropped_tiff_path = os.path.join(args.output_zarr_dir, f"{wsi_basename}_intermediate_crop.tiff")

    # ---------- Load scalefactors to get spot diameter for padding ----------
    spot_diameter_fullres = DEFAULT_SPOT_DIAMETER_FALLBACK
    if args.scalefactors_path and os.path.exists(args.scalefactors_path):
        try:
            with open(args.scalefactors_path) as f:
                sf = json.load(f)
                spot_diameter_fullres = sf.get("spot_diameter_fullres", DEFAULT_SPOT_DIAMETER_FALLBACK)
            logger.info(f"Using spot_diameter_fullres for padding = {spot_diameter_fullres}")
        except Exception as e:
            logger.warning(f"Could not load {args.scalefactors_path}: {e}. Using fallback spot diameter: {DEFAULT_SPOT_DIAMETER_FALLBACK}")
    else:
        if args.scalefactors_path: # Path provided but not found
             logger.warning(f"Scalefactors file {args.scalefactors_path} not found. Using fallback spot diameter: {DEFAULT_SPOT_DIAMETER_FALLBACK}")
        else: # Path not provided
             logger.info(f"Scalefactors file not provided. Using fallback spot diameter: {DEFAULT_SPOT_DIAMETER_FALLBACK}")

    padding_px = int(spot_diameter_fullres)

    # ---------- Determine crop coordinates from tissue_positions.parquet ----------
    if not os.path.exists(args.tissue_positions_path):
        logger.error(f"Tissue positions file not found: {args.tissue_positions_path}. Cannot proceed.")
        return

    try:
        tissue_pos_df = pd.read_parquet(args.tissue_positions_path)
        tissue_spots_df = tissue_pos_df[tissue_pos_df['in_tissue'] == 1]

        if tissue_spots_df.empty:
            logger.error(f"No spots found with 'in_tissue == 1' in {args.tissue_positions_path}. Cannot determine crop.")
            # Create a very small dummy crop to avoid crashing downstream if some output is expected
            x0, x1, y0, y1 = 0, args.tile_size // 2, 0, args.tile_size // 2 
        else:
            y0_spots = int(tissue_spots_df['pxl_row_in_fullres'].min())
            y1_spots = int(tissue_spots_df['pxl_row_in_fullres'].max())
            x0_spots = int(tissue_spots_df['pxl_col_in_fullres'].min())
            x1_spots = int(tissue_spots_df['pxl_col_in_fullres'].max())
            
            x0 = max(0, x0_spots - padding_px)
            y0 = max(0, y0_spots - padding_px)
            x1 = x1_spots + padding_px
            y1 = y1_spots + padding_px
            logger.info(f"Crop coords from tissue_positions (before image boundary clipping): x=[{x0},{x1}], y=[{y0},{y1}]")

    except Exception as e:
        logger.error(f"Could not process {args.tissue_positions_path}: {e}. Using fallback small crop area.")
        x0, x1, y0, y1 = 0, args.tile_size // 2, 0, args.tile_size // 2 

    logger.info(f"Calculated initial capture-area pixel coordinates (with padding): x=[{x0},{x1}], y=[{y0},{y1}]")

    # ---------- Crop the WSI and create debug visualization ----------
    try:
        with TiffFile(args.wsi_path) as tif:
            # Assuming the primary image series is the first one (index 0)
            # For multi-series files, one might need to inspect tif.series or select a specific level
            img_full_resolution = tif.pages[0].asarray(out="memmap") 
            logger.info(f"Original WSI shape: {img_full_resolution.shape}, dtype: {img_full_resolution.dtype}")
            
            # Ensure image is H, W, C for Pillow and consistent processing
            if img_full_resolution.ndim == 3 and img_full_resolution.shape[0] in [1, 3, 4]: # C, H, W
                if img_full_resolution.shape[0] == 1: # Grayscale with channel dim
                    img_full_resolution = np.squeeze(img_full_resolution, axis=0) # H,W
                else: # RGB or RGBA
                    img_full_resolution = np.transpose(img_full_resolution, (1, 2, 0)) # H, W, C
            
            if img_full_resolution.ndim == 2: # Grayscale H, W
                img_full_resolution = np.stack([img_full_resolution]*3, axis=-1) # H, W, 3
            elif img_full_resolution.ndim == 3 and img_full_resolution.shape[-1] == 4: # RGBA
                img_full_resolution = img_full_resolution[..., :3] # Convert to RGB
            elif img_full_resolution.ndim != 3 or img_full_resolution.shape[-1] != 3: # Not H,W,3
                logger.error(f"Unsupported image format after initial processing. Shape: {img_full_resolution.shape}. Expected H,W,3 (RGB).")
                return

            logger.info(f"Processed WSI shape for cropping: {img_full_resolution.shape}")

            img_h, img_w = img_full_resolution.shape[:2]
            x0_final = max(0, x0)
            y0_final = max(0, y0)
            x1_final = min(img_w, x1) 
            y1_final = min(img_h, y1)
            logger.info(f"Final capture-area pixel coordinates (clipped to image bounds {img_w}x{img_h}): x=[{x0_final},{x1_final}], y=[{y0_final},{y1_final}]")

            # --- Create and save debug visualization image ---
            if img_full_resolution.dtype == np.uint8 and x1_final > x0_final and y1_final > y0_final:
                try:
                    downscale_factor = max(1, min(img_w, img_h) // 1000, 20) # Dynamic downscale for large images
                    new_width = max(1, img_w // downscale_factor)
                    new_height = max(1, img_h // downscale_factor)
                    
                    # Create a copy for drawing to avoid modifying memmapped array if resizing directly
                    pil_img_full_for_debug = Image.fromarray(np.array(img_full_resolution)) 
                    pil_img_downscaled = pil_img_full_for_debug.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    draw = ImageDraw.Draw(pil_img_downscaled)
                    
                    rect_x0 = x0_final // downscale_factor
                    rect_y0 = y0_final // downscale_factor
                    rect_x1 = x1_final // downscale_factor
                    rect_y1 = y1_final // downscale_factor
                    
                    draw.rectangle([rect_x0, rect_y0, rect_x1, rect_y1], outline="green", width=max(1, new_width // 200))
                    pil_img_downscaled.save(debug_image_output_path)
                    logger.info(f"Saved debug image with crop box to: {debug_image_output_path}")
                except Exception as e_debug:
                    logger.warning(f"Could not create debug image: {e_debug}")
            else:
                logger.warning(f"Could not create debug image. Full image dtype: {img_full_resolution.dtype}, or crop region empty.")

            # --- Proceed with cropping for Zarr --- 
            if x0_final >= x1_final or y0_final >= y1_final:
                logger.error(f"Calculated crop coordinates [{x0_final}:{x1_final}, {y0_final}:{y1_final}] result in an empty region. Check tissue_positions.parquet or padding.")
                crop = np.zeros((args.tile_size, args.tile_size, 3), dtype=np.uint8) 
            else:
                crop = img_full_resolution[y0_final:y1_final, x0_final:x1_final].copy()
                if args.save_intermediate_crop:
                    try:
                        Image.fromarray(crop).save(intermediate_cropped_tiff_path, format='TIFF', compression='tiff_lzw')
                        logger.info(f"Saved intermediate cropped TIFF to: {intermediate_cropped_tiff_path}, shape: {crop.shape}")
                    except Exception as e_crop_save:
                        logger.warning(f"Could not save intermediate cropped TIFF: {e_crop_save}")

    except FileNotFoundError:
        logger.error(f"WSI file not found: {args.wsi_path}")
        return
    except Exception as e:
        logger.error(f"Error processing WSI file {args.wsi_path}: {e}", exc_info=True)
        return

    # ---------- Store tiles in a Zarr cube ----------
    if crop.shape[0] < args.tile_size or crop.shape[1] < args.tile_size:
        logger.warning(f"Crop dimensions ({crop.shape[0]}x{crop.shape[1]}) are smaller than tile_size ({args.tile_size}x{args.tile_size}). May result in few or no complete tiles.")

    if crop.shape[0] == 0 or crop.shape[1] == 0 or crop.ndim !=3 or crop.shape[2] !=3:
        logger.error(f"Skipping Zarr creation because crop is invalid or empty. Crop shape: {crop.shape}")
        return
    
    ny = (crop.shape[0] + args.tile_size - 1) // args.tile_size
    nx = (crop.shape[1] + args.tile_size - 1) // args.tile_size
    
    if ny == 0 or nx == 0:
        logger.error(f"Skipping Zarr creation as calculated tile dimensions are zero (ny={ny}, nx={nx}). Crop shape: {crop.shape}")
        return
    
    logger.info(f"Creating Zarr store at: {final_zarr_path} with dimensions: ny={ny}, nx={nx}")
    try:
        zr = zarr.open(
            final_zarr_path, mode="w",
            shape=(ny, nx, args.tile_size, args.tile_size, 3),
            chunks=(1, 1, args.tile_size, args.tile_size, 3), # Chunk by individual tile
            dtype="uint8",
            compressor=zarr.Blosc(cname="zstd", clevel=3, shuffle=zarr.Blosc.BITSHUFFLE)
        )

        for r in range(ny):
            for c in range(nx):
                yA, yB = r*args.tile_size, min((r+1)*args.tile_size, crop.shape[0])
                xA, xB = c*args.tile_size, min((c+1)*args.tile_size, crop.shape[1])
                tile = crop[yA:yB, xA:xB]

                if tile.shape[0] != args.tile_size or tile.shape[1] != args.tile_size:
                    pad_h = args.tile_size - tile.shape[0]
                    pad_w = args.tile_size - tile.shape[1]
                    tile = np.pad(tile, ((0,pad_h),(0,pad_w),(0,0)),
                                  constant_values=args.pad_color)
                zr[r, c, :, :, :] = tile.astype("uint8")
        logger.info(f"Zarr store ready → {final_zarr_path}   ({ny}×{nx} tiles)")
    except Exception as e:
        logger.error(f"Failed to create or write to Zarr store at {final_zarr_path}: {e}", exc_info=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop a WSI based on tissue positions and save as a tiled Zarr array.")
    parser.add_argument("--wsi_path", type=str, required=True, help="Absolute or relative path to the WSI file (e.g., .tiff, .svs, .btf).")
    parser.add_argument("--tissue_positions_path", type=str, required=True, help="Path to the tissue_positions.parquet file.")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional path to the scalefactors_json.json file for padding calculation.")
    parser.add_argument("--output_zarr_dir", type=str, required=True, help="Directory to save the output Zarr store and debug images.")
    parser.add_argument("--output_zarr_name", type=str, default="Visium_HD_crop_tiles", help="Basename for the output Zarr store (e.g., 'MyImage_tiles'). Default: 'Visium_HD_crop_tiles'.")
    parser.add_argument("--tile_size", type=int, default=DEFAULT_TILE_SIZE, help=f"Size of the individual tiles. Default: {DEFAULT_TILE_SIZE}")
    parser.add_argument("--pad_color", type=int, default=DEFAULT_PAD_COLOR, help=f"Padding color for incomplete tiles (0-255). Default: {DEFAULT_PAD_COLOR} (white).")
    parser.add_argument("--save_intermediate_crop", action='store_true', help="Also save the large cropped region as a TIFF file in the output directory.")

    cli_args = parser.parse_args()
    main(cli_args) 