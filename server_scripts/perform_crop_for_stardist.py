import os
import sys
import json
import numpy as np
import pandas as pd
import tifffile # Use tifffile for both reading and writing
from PIL import Image # Still useful for some operations, but not for saving the final TIFF
import logging
import argparse
import shutil # Although not used yet, good for future if needed
import xml.etree.ElementTree as ET # Added for XML parsing

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

# Default values (can be overridden by arguments or context)
DEFAULT_SPOT_DIAMETER_FULLRES = 30

def expand_path(path: str) -> str:
    """Expands user directory and resolves to absolute path."""
    return os.path.abspath(os.path.expanduser(path))

def crop_wsi(wsi_path: str, tissue_positions_path: str, scalefactors_path: str | None, output_cropped_tiff_path: str, target_magnification: float | None = None):
    """Crops the WSI to the tissue area based on spatial files and saves it as a TIFF."""
    original_wsi_basename = os.path.splitext(os.path.basename(wsi_path))[0]
    logger.info(f"Initiating cropping for WSI: {wsi_path}")
    logger.info(f"Using tissue positions: {tissue_positions_path}")
    logger.info(f"Outputting cropped TIFF to: {output_cropped_tiff_path}")

    # ---------- Load scalefactors for padding ----------
    spot_diameter_fullres = DEFAULT_SPOT_DIAMETER_FULLRES
    if scalefactors_path and os.path.exists(scalefactors_path):
        try:
            with open(scalefactors_path) as f:
                sf = json.load(f)
                spot_diameter_fullres = sf.get("spot_diameter_fullres", DEFAULT_SPOT_DIAMETER_FULLRES)
            logger.info(f"Using spot_diameter_fullres for padding = {spot_diameter_fullres}")
        except Exception as e:
            logger.warning(f"Could not load scalefactors_json.json from {scalefactors_path}: {e}. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")
    elif scalefactors_path:
        logger.warning(f"Scalefactors file {scalefactors_path} provided but not found. Using default padding.")
    else:
        logger.info(f"Scalefactors file not provided. Using default padding: {DEFAULT_SPOT_DIAMETER_FULLRES}.")
    
    padding_px = int(spot_diameter_fullres)

    # ---------- Determine crop coordinates from tissue_positions.parquet ----------
    if not os.path.exists(tissue_positions_path):
        logger.error(f"CRITICAL: tissue_positions.parquet not found at {tissue_positions_path}. Cannot determine crop for {wsi_path}.")
        sys.exit(1) # Exit with error for LSF to capture

    try:
        tissue_pos_df = pd.read_parquet(tissue_positions_path)
        tissue_spots_df = tissue_pos_df[tissue_pos_df['in_tissue'] == 1]

        if tissue_spots_df.empty:
            logger.error(f"CRITICAL: No spots found with 'in_tissue == 1' in {tissue_positions_path}. Cannot determine crop for {wsi_path}.")
            sys.exit(1)
        
        y0_spots = int(tissue_spots_df['pxl_row_in_fullres'].min())
        y1_spots = int(tissue_spots_df['pxl_row_in_fullres'].max())
        x0_spots = int(tissue_spots_df['pxl_col_in_fullres'].min())
        x1_spots = int(tissue_spots_df['pxl_col_in_fullres'].max())
        
        x0 = max(0, x0_spots - padding_px)
        y0 = max(0, y0_spots - padding_px)
        x1 = x1_spots + padding_px 
        y1 = y1_spots + padding_px
        logger.info(f"Calculated crop (pre-clipping): x=[{x0},{x1}], y=[{y0},{y1}] for {wsi_path}")

    except Exception as e:
        logger.error(f"CRITICAL: Could not process {tissue_positions_path}: {e}. Cannot determine crop for {wsi_path}.")
        sys.exit(1)

    # ---------- Crop the WSI ----------
    try:
        with tifffile.TiffFile(wsi_path) as tif:
            source_page = tif.pages[0]
            
            # --- Robust Metadata Transfer and Magnification Override ---
            final_image_description = None
            # Default to ~20x equivalent if nothing found or overridden
            calculated_pixels_per_cm = 36521.4

            # Try to get existing ImageDescription
            desc_tag = source_page.tags.get('ImageDescription')
            if desc_tag:
                original_description_value = desc_tag.value
                
                # Attempt to parse as OME-XML
                try:
                    root = ET.fromstring(original_description_value)
                    ns = {'OME': 'http://www.openmicroscopy.org/Schemas/OME/2015-01'}

                    # Determine the MPP to use: target_magnification (if provided) or existing OME-XML PhysicalSize
                    current_or_target_mpp_um = None

                    if target_magnification is not None:
                        current_or_target_mpp_um = 10.0 / target_magnification
                        logger.info(f"Using provided target magnification {target_magnification}x for OME-XML update.")
                    else:
                        # If no target_magnification, try to read from existing OME-XML PhysicalSize
                        pixels_element = root.find('.//OME:Pixels', ns)
                        if pixels_element is not None:
                            physical_size_x_str = pixels_element.attrib.get('PhysicalSizeX')
                            physical_size_x_unit = pixels_element.attrib.get('PhysicalSizeXUnit')
                            if physical_size_x_str and physical_size_x_unit == 'µm':
                                current_or_target_mpp_um = float(physical_size_x_str)
                                logger.info(f"Read existing OME-XML PhysicalSizeX: {current_or_target_mpp_um:.4f} µm/px.")
                    
                    # Now update OME-XML elements if we have a current_or_target_mpp_um
                    if current_or_target_mpp_um is not None:
                        pixels_element = root.find('.//OME:Pixels', ns)
                        if pixels_element is not None:
                            pixels_element.set('PhysicalSizeX', str(current_or_target_mpp_um))
                            pixels_element.set('PhysicalSizeY', str(current_or_target_mpp_um))
                            pixels_element.set('PhysicalSizeXUnit', 'um')
                            pixels_element.set('PhysicalSizeYUnit', 'um')
                            logger.info(f"Updated OME:Pixels PhysicalSizeX/Y to {current_or_target_mpp_um:.4f} um/px.")

                        objective_element = root.find('.//OME:Objective', ns)
                        if objective_element is not None and target_magnification is not None: # Only update NominalMagnification if target provided
                            objective_element.set('NominalMagnification', str(target_magnification))
                            logger.info(f"Updated OME:Objective NominalMagnification to {target_magnification}x.")
                        
                        # Serialize the (potentially modified) XML back to string
                        final_image_description = ET.tostring(root, encoding='unicode', xml_declaration=True)
                        logger.info("OME-XML ImageDescription processed (potentially modified).")
                    else: # OME-XML present, but no target_magnification AND no PhysicalSizeX
                        logger.warning("OME-XML found, but neither target magnification provided nor PhysicalSizeX found. Using default resolution.")
                        final_image_description = original_description_value.encode('ascii', 'ignore').decode('ascii') # Just copy original
                        
                except ET.ParseError as e:
                    logger.warning(f"ImageDescription is not valid XML: {e}. Attempting to transfer as plain text.")
                    final_image_description = original_description_value.encode('ascii', 'ignore').decode('ascii')
                except Exception as e:
                    logger.warning(f"Error during OME-XML processing: {e}. Attempting to transfer as plain text.", exc_info=True)
                    final_image_description = original_description_value.encode('ascii', 'ignore').decode('ascii')
            else:
                logger.warning("ImageDescription tag not found in source WSI.")

            # --- Determine final pixels_per_cm for TIFF Resolution tags ---
            if target_magnification is not None:
                # Use the target magnification to derive pixels_per_cm directly
                target_mpp_um = 10.0 / target_magnification
                calculated_pixels_per_cm = 10000.0 / target_mpp_um
                logger.info(f"Setting output TIFF resolution based on target magnification: {calculated_pixels_per_cm:.2f} pixels/cm.")
            elif 'current_or_target_mpp_um' in locals() and current_or_target_mpp_um is not None: # This means OME-XML was parsed and had PhysicalSizeX
                calculated_pixels_per_cm = 10000.0 / current_or_target_mpp_um
                logger.info(f"Setting output TIFF resolution based on existing OME-XML: {calculated_pixels_per_cm:.2f} pixels/cm.")
            else:
                # Fallback to default if no target_magnification and no valid OME-XML PhysicalSize found
                logger.info("No explicit magnification/MPP or OME-XML PhysicalSize found. Using default output TIFF resolution.")
                # calculated_pixels_per_cm already defaults to 36521.4

            # ---------- Prepare kwargs for tifffile.imwrite in ascending tag order ----------
            # We build a dictionary of keyword arguments in the strict order of their
            # corresponding TIFF tag numbers to ensure compliance.
            imwrite_kwargs = {}

            # Tag 259: Compression
            imwrite_kwargs['compression'] = 'lzw'
            
            # Tag 262: Photometric Interpretation
            imwrite_kwargs['photometric'] = 'rgb'
            
            # Tag 270: ImageDescription
            if final_image_description:
                final_image_description = (
                    final_image_description
                    .replace("µm", "um")                   # micro‑meter -> ASCII
                    .encode("ascii", "xmlcharrefreplace")  # escape any remaining non‑ASCII
                    .decode("ascii")
                )
                imwrite_kwargs["description"] = final_image_description


            # Tags 282, 283: XResolution, YResolution
            imwrite_kwargs["resolution"] = (
                calculated_pixels_per_cm,
                calculated_pixels_per_cm,
            )

            # Tag 296: ResolutionUnit
            imwrite_kwargs["resolutionunit"] = "centimeter"

            # Tags 322, 323: TileWidth, TileLength
            imwrite_kwargs['tile'] = (512, 512)

            img_full_resolution = source_page.asarray(out="memmap")
            logger.info(f"Full resolution image shape: {img_full_resolution.shape}, dtype: {img_full_resolution.dtype}")

            # Standardize image to H, W, C (RGB)
            if img_full_resolution.ndim == 3 and img_full_resolution.shape[0] in [1, 3, 4]: # C, H, W or Greyscale, C, H, W
                if img_full_resolution.shape[0] == 1: # Greyscale, C, H, W -> H, W
                    img_full_resolution = np.squeeze(img_full_resolution, axis=0)
                else: # C, H, W -> H, W, C
                    img_full_resolution = np.transpose(img_full_resolution, (1, 2, 0))
            
            if img_full_resolution.ndim == 2: # H, W (grayscale)
                img_full_resolution = np.stack([img_full_resolution]*3, axis=-1) # H, W, 3
            
            if img_full_resolution.shape[-1] == 4: # H, W, 4 (RGBA)
                img_full_resolution = img_full_resolution[..., :3] # H, W, 3 (RGB)
            
            if img_full_resolution.ndim != 3 or img_full_resolution.shape[-1] != 3:
                 logger.error(f"CRITICAL: Unsupported image channel count after normalization: {img_full_resolution.shape} for {wsi_path}")
                 sys.exit(1)
            
            img_h, img_w = img_full_resolution.shape[:2]
            x0_final = max(0, x0)
            y0_final = max(0, y0)
            x1_final = min(img_w, x1) 
            y1_final = min(img_h, y1)
            logger.info(f"Final crop coordinates (clipped to image bounds {img_w}x{img_h}): x=[{x0_final},{x1_final}], y=[{y0_final},{y1_final}]")

            if x0_final >= x1_final or y0_final >= y1_final:
                logger.error(f"CRITICAL: Calculated crop [{x0_final}:{x1_final}, {y0_final}:{y1_final}] results in an empty region for {wsi_path}.")
                sys.exit(1)
            
            # This is now a memory-mapped view into the source file. No .copy() is made.
            cropped_img_np = img_full_resolution[y0_final:y1_final, x0_final:x1_final]
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_cropped_tiff_path), exist_ok=True)
        
        # Ensure data type is uint8 for TIFF saving, without making a full copy if possible.
        if cropped_img_np.dtype != np.uint8:
            logger.warning(f"Cropped image dtype is {cropped_img_np.dtype}, attempting to convert to uint8.")
            if np.issubdtype(cropped_img_np.dtype, np.floating) and cropped_img_np.max() <= 1.0 and cropped_img_np.min() >= 0.0:
                 cropped_img_np = (cropped_img_np * 255).astype(np.uint8)
            elif np.issubdtype(cropped_img_np.dtype, np.integer) and cropped_img_np.min() >=0 and cropped_img_np.max() <=255:
                 cropped_img_np = cropped_img_np.astype(np.uint8)
            else: # General case, clamp and scale if necessary, might not be ideal for all types
                 logger.info("Attempting general scaling to uint8. This might not be optimal for all input dtypes.")
                 cropped_img_np = np.clip(cropped_img_np, 0, None) # Clip negative values if any
                 max_val = cropped_img_np.max()
                 if max_val > 255:
                     logger.warning(f"Max value {max_val} > 255, scaling down.")
                     cropped_img_np = (cropped_img_np / max_val * 255).astype(np.uint8)
                 else:
                     cropped_img_np = cropped_img_np.astype(np.uint8)

        # Use tifffile to save the image with all the metadata we collected.
        # By passing the ordered dictionary, we ensure tags are written correctly.
        tifffile.imwrite(
            output_cropped_tiff_path,
            cropped_img_np,
            **imwrite_kwargs
        )
        logger.info(f"Successfully saved temporary cropped TIFF with transferred metadata: {output_cropped_tiff_path}")

    except FileNotFoundError:
        logger.error(f"CRITICAL: WSI file not found during cropping attempt: {wsi_path}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"CRITICAL: Error during WSI processing or cropping for {wsi_path}: {e}", exc_info=True)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Crop a WSI to the tissue area and save as a temporary TIFF.")
    parser.add_argument("--wsi_path", type=str, required=True, help="Path to the input WSI file.")
    parser.add_argument("--tissue_positions_path", type=str, required=True, help="Path to the tissue_positions.parquet file.")
    parser.add_argument("--scalefactors_path", type=str, default=None, help="Optional path to the scalefactors_json.json file for padding.")
    parser.add_argument("--output_cropped_tiff_path", type=str, required=True, help="Full path to save the output cropped TIFF image.")
    parser.add_argument("--target_magnification", type=float, default=None, help="Optional: Desired nominal magnification for the output TIFF (e.g., 40, 80). If set, overrides image metadata.")
    
    args = parser.parse_args()

    # Expand paths for robustness
    wsi_path_abs = expand_path(args.wsi_path)
    tissue_positions_path_abs = expand_path(args.tissue_positions_path)
    scalefactors_path_abs = expand_path(args.scalefactors_path) if args.scalefactors_path else None
    output_cropped_tiff_path_abs = expand_path(args.output_cropped_tiff_path)

    crop_wsi(
        wsi_path_abs,
        tissue_positions_path_abs,
        scalefactors_path_abs,
        output_cropped_tiff_path_abs,
        args.target_magnification
    )
    logger.info(f"Cropping script finished for WSI: {wsi_path_abs}")

if __name__ == "__main__":
    main() 