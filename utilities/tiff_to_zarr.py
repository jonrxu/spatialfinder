import numpy as np
import zarr
from tifffile import TiffFile

# Parameters
tiff_path = "../visium_data/Visium_HD_Human_Colon_Cancer_tissue_image.tiff"
zarr_path = "../visium_data/colon_cancer_slide.zarr"
tile_size = 256

with TiffFile(tiff_path) as tif:
    page  = tif.pages[0]
    print("Attempting to load image with memmap (this may take a while)...")
    image = page.asarray(out='memmap')  # avoids RAM overload
    print("Image loaded successfully.")

# Make sure image is H, W, 3 as before (fix if necessary)
if image.ndim == 2:
    image = np.stack([image] * 3, axis=-1)  # grayscale → RGB
elif image.shape[0] == 3 and image.ndim == 3:
    image = np.transpose(image, (1, 2, 0))  # (C, H, W) → (H, W, C)
elif image.shape[-1] == 4:
    image = image[..., :3]  # discard alpha if RGBA
elif image.shape[-1] != 3:
    raise ValueError(f"Unexpected channel count in shape: {image.shape}")

print(f"Fixed image shape: {image.shape}")

H, W, C = image.shape
num_rows = (H + tile_size - 1) // tile_size
num_cols = (W + tile_size - 1) // tile_size

# Create zarr array (auto-compresses with Blosc, very fast)
zarr_array = zarr.open(
    zarr_path,
    mode='w',
    shape=(num_rows, num_cols, tile_size, tile_size, 3),
    dtype='uint8',
    chunks=(1, 1, tile_size, tile_size, 3),  # chunk per tile
    compressor=zarr.Blosc(cname='zstd', clevel=3, shuffle=2)
)

# Write tiles into Zarr store
for row in range(num_rows):
    y0 = row * tile_size
    y1 = min(y0 + tile_size, H)
    for col in range(num_cols):
        x0 = col * tile_size
        x1 = min(x0 + tile_size, W)
        tile = image[y0:y1, x0:x1]

        # pad edge tiles if needed
        if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
            pad_h = tile_size - tile.shape[0]
            pad_w = tile_size - tile.shape[1]
            tile = np.pad(
                tile,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode='constant',
                constant_values=255  # white pad
            )
        zarr_array[row, col, :, :, :] = tile.astype(np.uint8)

print(f"Zarr store ready: {zarr_path}  ({num_rows} x {num_cols} tiles, {tile_size}x{tile_size})")