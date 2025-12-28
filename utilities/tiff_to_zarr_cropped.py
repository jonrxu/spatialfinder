import base64, json, zarr, numpy as np
from tifffile import TiffFile
from PIL import Image, ImageDraw
import pandas as pd

# ---------- paths ----------
# align_json   = "../visium_data/Visium_HD_Human_Colon_Cancer_alignment_file.json" # --- No longer using align_json
tiff_path    = "../visium_data/Visium_HD_Human_Colon_Cancer_tissue_image.tiff"
cropped_tiff = "../visium_data/Visium_HD_crop.tiff"
tile_zarr    = "../visium_data/Visium_HD_crop_tiles.zarr"

# +++ Paths for Space Ranger binned outputs +++
tissue_positions_path = "../visium_data/binned_outputs/square_008um/spatial/tissue_positions.parquet"
scalefactors_path = "../visium_data/binned_outputs/square_008um/spatial/scalefactors_json.json"

crop_preview_path = "../visium_data/full_image_with_crop_box.png"

tile_size    = 224
pad_color    = 255  # white

# ---------- Load scalefactors to get spot diameter for padding ----------
spot_diameter_fullres = 0 # Default
try:
    with open(scalefactors_path) as f:
        sf = json.load(f)
        spot_diameter_fullres = sf.get("spot_diameter_fullres", 30) # Use 30 as fallback
    logger.debug(f" spot_diameter_fullres for padding = {spot_diameter_fullres}")
except Exception as e:
    print(f"Warning: Could not load scalefactors_json.json for spot diameter: {e}. Using default padding.")
    spot_diameter_fullres = 30 # Default padding if file is missing or problematic

padding_px = int(spot_diameter_fullres) # Pad by one spot diameter

# ---------- Determine crop coordinates from tissue_positions.parquet ----------
try:
    tissue_pos_df = pd.read_parquet(tissue_positions_path)
    tissue_spots_df = tissue_pos_df[tissue_pos_df['in_tissue'] == 1]

    if tissue_spots_df.empty:
        print("ERROR: No spots found with 'in_tissue == 1' in tissue_positions.parquet. Cannot determine crop.")
        x0, x1, y0, y1 = 0, 100, 0, 100 # Small default to avoid crashing later, but indicates error
    else:
        # Get min/max from the full-resolution pixel columns
        y0_spots = int(tissue_spots_df['pxl_row_in_fullres'].min())
        y1_spots = int(tissue_spots_df['pxl_row_in_fullres'].max())
        x0_spots = int(tissue_spots_df['pxl_col_in_fullres'].min())
        x1_spots = int(tissue_spots_df['pxl_col_in_fullres'].max())
        
        # Add padding
        x0 = max(0, x0_spots - padding_px)
        y0 = max(0, y0_spots - padding_px)
        x1 = x1_spots + padding_px # We will clip to image bounds later
        y1 = y1_spots + padding_px # We will clip to image bounds later
        
        logger.debug(f" Coords from tissue_positions (before padding): x=[{x0_spots},{x1_spots}], y=[{y0_spots},{y1_spots}]")
except Exception as e:
    print(f"ERROR: Could not process {tissue_positions_path}: {e}. Using default small crop area.")
    x0, x1, y0, y1 = 0, 100, 0, 100 # Fallback crop coordinates

print(f"Calculated capture-area pixel coordinates (with padding): x=[{x0},{x1}], y=[{y0},{y1}]")


# ---------- crop the BigTIFF and create debug visualization ----------
with TiffFile(tiff_path) as tif:
    img_full_resolution = tif.pages[0].asarray(out="memmap") 
    # logger.debug(f" img_full_resolution.shape={img_full_resolution.shape}, img_full_resolution.dtype={img_full_resolution.dtype} (before transpose)")
    
    # Ensure image is H, W, C for Pillow and consistent processing
    if img_full_resolution.ndim == 3 and img_full_resolution.shape[0] == 3:
        img_full_resolution = np.transpose(img_full_resolution, (1, 2, 0))
    elif img_full_resolution.ndim == 2:
        img_full_resolution = np.stack([img_full_resolution]*3, axis=-1)
    elif img_full_resolution.shape[-1] == 4:
        img_full_resolution = img_full_resolution[..., :3]
    # logger.debug(f" img_full_resolution.shape={img_full_resolution.shape}, img_full_resolution.dtype={img_full_resolution.dtype} (after potential transpose/conversion)")

    # Clip padded coordinates to actual image dimensions
    img_h, img_w = img_full_resolution.shape[:2]
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(img_w, x1) 
    y1 = min(img_h, y1)
    logger.debug(f" Final capture-area pixel coordinates (clipped to image bounds): x=[{x0},{x1}], y=[{y0},{y1}]")

    # --- Create and save debug visualization image ---
    if img_full_resolution.ndim ==3 and img_full_resolution.shape[2] == 3 and img_full_resolution.dtype == np.uint8:
        downscale_factor = 20 
        new_width = max(1, img_full_resolution.shape[1] // downscale_factor)
        new_height = max(1, img_full_resolution.shape[0] // downscale_factor)
        
        pil_img_full_for_debug = Image.fromarray(np.array(img_full_resolution)) 
        pil_img_downscaled = pil_img_full_for_debug.resize((new_width, new_height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(pil_img_downscaled)
        
        rect_x0 = x0 // downscale_factor
        rect_y0 = y0 // downscale_factor
        rect_x1 = x1 // downscale_factor
        rect_y1 = y1 // downscale_factor
        
        draw.rectangle([rect_x0, rect_y0, rect_x1, rect_y1], outline="green", width=5) # Changed to green, thicker line
        pil_img_downscaled.save(crop_preview_path)
        print(f"Saved debug image with crop box to: {crop_preview_path}")
    else:
        logger.debug(f" Could not create debug image. Full image shape: {img_full_resolution.shape}, dtype: {img_full_resolution.dtype}")

    # --- Proceed with cropping for Zarr --- 
    if x0 >= x1 or y0 >= y1:
        print(f"ERROR: Calculated crop coordinates [{x0}:{x1}, {y0}:{y1}] result in an empty region. Check tissue_positions.parquet or padding.")
        crop = np.zeros((tile_size, tile_size, 3), dtype=np.uint8) 
    else:
        crop = img_full_resolution[y0:y1, x0:x1].copy() # Note: y1 and x1 are exclusive for slicing
        Image.fromarray(crop).save(cropped_tiff)
        print("Saved actual cropped TIFF to:", cropped_tiff, crop.shape)


# ---------- OPTIONAL: store tiles in a fast Zarr cube ----------
if crop.shape[0] < tile_size or crop.shape[1] < tile_size:
    print(f"Warning: Crop dimensions ({crop.shape[0]}x{crop.shape[1]}) are smaller than tile_size ({tile_size}x{tile_size}). May result in few or no tiles.")

if crop.shape[0] == 0 or crop.shape[1] == 0 or crop.ndim !=3 or crop.shape[2] !=3:
    print(f"Skipping Zarr creation because crop is invalid or empty. Crop shape: {crop.shape}")
else:
    ny = (crop.shape[0] + tile_size - 1) // tile_size
    nx = (crop.shape[1] + tile_size - 1) // tile_size
    
    if ny == 0 or nx == 0:
        print(f"Skipping Zarr creation as calculated tile dimensions are zero (ny={ny}, nx={nx}). Crop shape: {crop.shape}")
    else:
        logger.debug(f" Zarr dimensions: ny={ny}, nx={nx}")
        zr = zarr.open(
            tile_zarr, mode="w",
            shape=(ny, nx, tile_size, tile_size, 3),
            chunks=(1, 1, tile_size, tile_size, 3),
            dtype="uint8",
            compressor=zarr.Blosc(cname="zstd", clevel=3, shuffle=2)
        )

        for r in range(ny):
            for c in range(nx):
                yA, yB = r*tile_size, min((r+1)*tile_size, crop.shape[0])
                xA, xB = c*tile_size, min((c+1)*tile_size, crop.shape[1])
                tile = crop[yA:yB, xA:xB]

                if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                    pad_h = tile_size - tile.shape[0]
                    pad_w = tile_size - tile.shape[1]
                    tile = np.pad(tile, ((0,pad_h),(0,pad_w),(0,0)),
                                  constant_values=pad_color)
                zr[r, c, :, :, :] = tile.astype("uint8")

        print(f"Zarr ready → {tile_zarr}   ({ny}×{nx} tiles)")