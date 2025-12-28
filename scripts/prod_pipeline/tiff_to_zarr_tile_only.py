import os
import json
import zarr
import numpy as np
from tifffile import TiffFile
from PIL import Image, ImageDraw, ImageOps
import argparse
import logging
import sys
# Try to import optional dependencies for masking
try:
    import cv2
    from skimage import morphology
    from skimage.measure import label, regionprops
    MASKING_LIBS_AVAILABLE = True
except ImportError:
    MASKING_LIBS_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DEFAULT_TILE_SIZE = 224
DEFAULT_PAD_COLOR = 255  # white

def draw_grid_on_image(img_array: np.ndarray, output_path: str, tile_dim: int, downsample: int = 20, color: str = "blue", width: int = 2):
    """
    Downsamples an image array, draws a grid on it, and saves the result.
    """
    logger.info(f"Generating downsampled grid visualization at: {output_path}")
    try:
        height_img, width_img = img_array.shape[:2]
        logger.info(f"Original image for grid: {width_img}x{height_img}")

        img = Image.fromarray(img_array)
        
        new_width = max(1, width_img // downsample)
        new_height = max(1, height_img // downsample)
        img_downsampled = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img_downsampled)

        grid_spacing = tile_dim // downsample
        if grid_spacing == 0:
            logger.warning("Tile size is smaller than downsample factor. Grid lines will not be drawn.")
            grid_spacing = 1

        for x in range(0, new_width, grid_spacing):
            draw.line([(x, 0), (x, new_height)], fill=color, width=width)
        for y in range(0, new_height, grid_spacing):
            draw.line([(0, y), (new_width, y)], fill=color, width=width)
        
        img_downsampled.save(output_path)
        logger.info(f"Successfully saved downsampled image with grid to: {output_path}")

    except Exception as e:
        logger.error(f"Failed to create or save grid image: {e}", exc_info=True)

def create_tissue_mask(
    img_array: np.ndarray, 
    downsample_factor: int = 20,
    save_path: str = None
) -> np.ndarray | None:
    """
    Creates a binary mask to identify tissue, filtering out whitespace.
    The logic is adapted from the effective implementation in `musk_for_embedding.py`.
    It uses a multi-stage approach to handle common WSI artifacts.
    """
    if not MASKING_LIBS_AVAILABLE:
        logger.error("Masking libraries (OpenCV, scikit-image) not installed. Cannot create tissue mask.")
        return None

    logger.info(f"Creating tissue mask with downsample factor: {downsample_factor} using MUSK-style logic.")
    
    try:
        # 1. Downsample and convert to grayscale
        height_orig, width_orig = img_array.shape[:2]
        new_width = max(1, width_orig // downsample_factor)
        new_height = max(1, height_orig // downsample_factor)
        
        img_pil = Image.fromarray(img_array)
        thumb = img_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # 1. Convert to HSV and create mask from the Saturation channel
        hsv_thumb = cv2.cvtColor(np.array(thumb), cv2.COLOR_RGB2HSV)
        h, w, _ = hsv_thumb.shape
        saturation_channel = hsv_thumb[:, :, 1]

        # A low saturation threshold effectively separates tissue (color) from background (no color)
        saturation_threshold = 25 # Tunable parameter
        _, mask = cv2.threshold(saturation_channel, saturation_threshold, 255, cv2.THRESH_BINARY)
        mask = mask.astype(bool)
        
        # 2. Morphological closing – bridge small gaps / tears (tuned to be less aggressive)
        mask = morphology.binary_closing(mask, morphology.disk(4))

        # 3. Fill larger holes inside tissue islands (tuned to be less aggressive)
        mask = morphology.remove_small_holes(mask, area_threshold=int(0.0008 * h * w))

        # 4. Keep only tissue regions whose area exceeds a minimum threshold (tuned to be less aggressive)
        min_area = max(int(0.0004 * h * w), 1500)
        label_img = label(mask)
        mask_clean = np.zeros_like(mask, dtype=bool)
        for region in regionprops(label_img):
            if region.area >= min_area:
                mask_clean[label_img == region.label] = True
        mask = mask_clean

        # The edge artifact removal step is less critical with HSV but kept for robustness
        edge_width_ratio = 0.04
        margin_y = int(h * edge_width_ratio)
        margin_x = int(w * edge_width_ratio)

        edge_mask = np.zeros_like(mask, dtype=bool)
        edge_mask[:margin_y, :]  = True
        edge_mask[-margin_y:, :] = True
        edge_mask[:, :margin_x]  = True
        edge_mask[:, -margin_x:] = True

        label_img2 = label(mask)
        artifact_mask = np.zeros_like(mask, dtype=bool)
        for region in regionprops(label_img2):
            # Apply a stricter size threshold for edge-touching regions
            if region.area < max(int(0.003 * h * w), 5000) * 1.5:
                coords = region.coords
                if np.any(edge_mask[coords[:, 0], coords[:, 1]]):
                    artifact_mask[label_img2 == region.label] = True
        
        # Final mask: tissue minus artifacts
        final_mask = (mask & (~artifact_mask)).astype(np.uint8)
        logger.info("Tissue mask created successfully.")

        # 7. Save debug images if a path is provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            base_name, ext = os.path.splitext(save_path)
            mask_filename = f"{base_name}_mask.png"
            overlay_filename = f"{base_name}_overlay.png"
            
            # Save final binary mask
            cv2.imwrite(mask_filename, final_mask * 255)
            logger.info(f"Saved binary mask to: {mask_filename}")
            
            # Create and save overlay
            contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            overlay = np.array(thumb)
            cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
            cv2.imwrite(overlay_filename, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            logger.info(f"Saved mask overlay to: {overlay_filename}")
            
        return final_mask

    except Exception as e:
        logger.error(f"Failed to create tissue mask: {e}", exc_info=True)
        return None

def main(args):
    logger.info(f"Starting TILE-ONLY process for: {args.input_tiff_path}")
    logger.info(f"Output Zarr directory: {args.output_zarr_dir}")
    logger.info(f"Output Zarr name: {args.output_zarr_name}")
    logger.info(f"Tile size: {args.tile_size}")

    os.makedirs(args.output_zarr_dir, exist_ok=True)

    tiff_basename = os.path.splitext(os.path.basename(args.input_tiff_path))[0]
    final_zarr_path = os.path.join(args.output_zarr_dir, args.output_zarr_name + ".zarr")

    # TILE-ONLY MODE: Directly use the input image as the crop
    logger.info("Loading pre-cropped image for tiling.")
    crop = None
    try:
        with TiffFile(args.input_tiff_path) as tif:
            img_full_resolution = tif.pages[0].asarray(out="memmap")
            
            # Normalize image shape to H, W, C (RGB)
            if img_full_resolution.ndim == 3 and img_full_resolution.shape[0] in [1, 3, 4]:
                if img_full_resolution.shape[0] == 1:
                    img_full_resolution = np.squeeze(img_full_resolution, axis=0)
                else:
                    img_full_resolution = np.transpose(img_full_resolution, (1, 2, 0))
            if img_full_resolution.ndim == 2:
                img_full_resolution = np.stack([img_full_resolution]*3, axis=-1)
            elif img_full_resolution.shape[-1] == 4:
                img_full_resolution = img_full_resolution[..., :3]
            
            if img_full_resolution.ndim != 3 or img_full_resolution.shape[-1] != 3:
                logger.error(f"Unsupported image format. Shape: {img_full_resolution.shape}. Expected H,W,3 (RGB).")
                sys.exit(1)

            crop = img_full_resolution.copy()
            logger.info(f"Loaded pre-cropped image. Shape: {crop.shape}")

    except FileNotFoundError:
        logger.error(f"Input TIFF file not found: {args.input_tiff_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error processing input TIFF file {args.input_tiff_path}: {e}", exc_info=True)
        sys.exit(1)

    # ---------- Create tissue mask (optional) ----------
    tissue_mask = None
    if args.use_tissue_mask:
        tissue_mask = create_tissue_mask(
            img_array=crop,
            save_path=args.save_mask_path
        )
        if tissue_mask is None:
            logger.error("Failed to generate tissue mask. Aborting pipeline.")
            sys.exit(1)

    # ---------- Generate grid visualization (optional) ----------
    if args.output_grid_image_path:
        if crop is not None and crop.shape[0] > 0 and crop.shape[1] > 0:
            draw_grid_on_image(
                img_array=crop,
                output_path=args.output_grid_image_path,
                tile_dim=args.tile_size
            )
        else:
            logger.warning("Skipping grid visualization because the loaded image is invalid or empty.")

    # ---------- Store tiles in a Zarr cube ----------
    if crop is None or crop.shape[0] == 0 or crop.shape[1] == 0 or crop.ndim !=3 or crop.shape[2] !=3:
        logger.error(f"Skipping Zarr creation because input image is invalid or empty. Image shape: {crop.shape if crop is not None else 'None'}")
        sys.exit(1)

    if crop.shape[0] < args.tile_size or crop.shape[1] < args.tile_size:
        logger.warning(f"Input image dimensions ({crop.shape[0]}x{crop.shape[1]}) are smaller than tile_size ({args.tile_size}x{args.tile_size}). May result in few or no complete tiles.")

    ny = (crop.shape[0] + args.tile_size - 1) // args.tile_size
    nx = (crop.shape[1] + args.tile_size - 1) // args.tile_size
    
    if ny == 0 or nx == 0:
        logger.error(f"Skipping Zarr creation as calculated tile dimensions are zero (ny={ny}, nx={nx}). Input image shape: {crop.shape}")
        sys.exit(1)
    
    logger.info(f"Creating Zarr store at: {final_zarr_path} with dimensions: ny={ny}, nx={nx}")
    try:
        zr = zarr.open(
            final_zarr_path, mode="w",
            shape=(ny, nx, args.tile_size, args.tile_size, 3),
            chunks=(1, 1, args.tile_size, args.tile_size, 3), # Chunk by individual tile
            dtype="uint8",
            compressor=zarr.Blosc(cname="zstd", clevel=3, shuffle=zarr.Blosc.BITSHUFFLE)
        )
        
        background_tiles_skipped = 0
        downsample_factor_for_mask = crop.shape[1] // tissue_mask.shape[1] if tissue_mask is not None else 1

        for r in range(ny):
            for c in range(nx):
                extract_real_tile = True
                
                if tissue_mask is not None:
                    yA = r * args.tile_size // downsample_factor_for_mask
                    yB = min((r + 1) * args.tile_size // downsample_factor_for_mask, tissue_mask.shape[0])
                    xA = c * args.tile_size // downsample_factor_for_mask
                    xB = min((c + 1) * args.tile_size // downsample_factor_for_mask, tissue_mask.shape[1])
                    
                    tile_mask = tissue_mask[yA:yB, xA:xB]
                    if tile_mask.size > 0:
                        tissue_fraction = np.mean(tile_mask)
                        if tissue_fraction < 0.2:
                            extract_real_tile = False
                    else:
                        extract_real_tile = False
                
                if extract_real_tile:
                    yA, yB = r*args.tile_size, min((r+1)*args.tile_size, crop.shape[0])
                    xA, xB = c*args.tile_size, min((c+1)*args.tile_size, crop.shape[1])
                    tile = crop[yA:yB, xA:xB]

                    if tile.shape[0] != args.tile_size or tile.shape[1] != args.tile_size:
                        pad_h = args.tile_size - tile.shape[0]
                        pad_w = args.tile_size - tile.shape[1]
                        tile = np.pad(tile, ((0,pad_h),(0,pad_w),(0,0)),
                                      constant_values=args.pad_color)
                else:
                    # It's a background tile, so create a blank white tile
                    tile = np.full((args.tile_size, args.tile_size, 3), args.pad_color, dtype=np.uint8)
                    background_tiles_skipped += 1

                zr[r, c, :, :, :] = tile.astype("uint8")
        
        if tissue_mask is not None:
            logger.info(f"Masking complete. Skipped {background_tiles_skipped} background tiles.")
        logger.info(f"Zarr store ready → {final_zarr_path}   ({ny}×{nx} tiles)")
    except Exception as e:
        logger.error(f"Failed to create or write to Zarr store at {final_zarr_path}: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a cropped TIFF to a tiled Zarr array.")
    
    parser.add_argument("--input_tiff_path", type=str, required=True, help="Path to the input cropped TIFF file.")
    parser.add_argument("--output_zarr_dir", type=str, required=True, help="Directory to save the output Zarr store.")
    parser.add_argument("--output_zarr_name", type=str, default="Visium_HD_crop_tiles", help="Basename for the output Zarr store (e.g., 'MyImage_tiles'). Default: 'Visium_HD_crop_tiles'.")
    parser.add_argument("--tile_size", type=int, default=DEFAULT_TILE_SIZE, help=f"Size of the individual tiles. Default: {DEFAULT_TILE_SIZE}")
    parser.add_argument("--pad_color", type=int, default=DEFAULT_PAD_COLOR, help=f"Padding color for incomplete tiles (0-255). Default: {DEFAULT_PAD_COLOR} (white).")
    parser.add_argument("--output_grid_image_path", type=str, required=False, default=None, help="Optional path to save a downsampled visualization of the image with a grid.")
    parser.add_argument("--use_tissue_mask", action="store_true", help="Enable the creation and use of a tissue mask to filter background tiles.")
    parser.add_argument("--save_mask_path", type=str, default=None, help="Optional path to save the generated tissue mask and overlay for debugging. Requires --use_tissue_mask.")

    cli_args = parser.parse_args()
    main(cli_args) 