import os
import sys
import gc
import logging
import numpy as np
import zarr
import torch
from PIL import Image
from tqdm import tqdm
from typing import List, Tuple, Iterator
from umap import UMAP
from io import BytesIO

# Add project root to sys.path
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_script_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# NOTE: Requires models.musk_for_embedding from TissueLab Model Zoo
# See: https://github.com/zhihuanglab/Tissuelab-Model-Zoo
from models.musk_for_embedding import MUSK

def get_available_cuda_device():
    """Find and return first usable CUDA device, or CPU as fallback."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    
    for i in range(torch.cuda.device_count()):
        try:
            device = torch.device(f"cuda:{i}")
            torch.tensor([1.0], device=device)
            return device
        except Exception:
            continue
    return torch.device("cpu")

# Configuration (update paths for your environment)
TILE_ZARR_PATH = os.path.join(project_root, "outputs/tiles.zarr")
MUSK_MODEL_PATH_LOCAL = None
EMBEDDINGS_ZARR_PATH = os.path.join(project_root, "outputs/embeddings.zarr")
EMBEDDING_COORDS_ZARR_PATH = os.path.join(project_root, "outputs/embedding_coords.zarr")
FIGURES_DIR = os.path.join(project_root, "figures")
PLOT_OUTPUT_PATH = os.path.join(FIGURES_DIR, "musk_embeddings_umap.png")

BATCH_SIZE_MUSK_INFERENCE = 4
PROCESSING_BATCH_SIZE_GENERATOR = 16
MAX_TOTAL_PATCHES_TO_PROCESS = -1

DEVICE = get_available_cuda_device()
if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers: # Avoid adding multiple handlers if logger already configured
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

logger = get_logger(__name__)

def yield_patch_batches(zarr_path: str, processing_batch_size: int, max_total_patches_to_yield: int = -1) -> Iterator[Tuple[List[Image.Image], List[Tuple[int, int]]]]:
    logger_yield = get_logger(__name__ + ".yield_patch_batches")
    logger_yield.info(f"Starting to yield patch batches from: {zarr_path}")
    if not os.path.exists(zarr_path):
        logger_yield.error(f"Zarr tile store not found at {zarr_path}.")
        raise FileNotFoundError(f"Zarr tile store not found at {zarr_path}")

    z_array = zarr.open(zarr_path, mode='r')
    current_batch_images = []
    current_batch_coords = []
    total_valid_patches_yielded = 0

    for r_idx in range(z_array.shape[0]):
        for c_idx in range(z_array.shape[1]):
            if max_total_patches_to_yield > 0 and total_valid_patches_yielded >= max_total_patches_to_yield:
                logger_yield.info(f"Reached max_total_patches_to_yield ({max_total_patches_to_yield}). Stopping patch yielding.")
                if current_batch_images:
                    yield current_batch_images, current_batch_coords
                return

            patch_np = z_array[r_idx, c_idx, :, :, :]
            if patch_np.shape == (224, 224, 3) and patch_np.dtype == np.uint8:
                # Filter out completely white or black patches
                if not np.all(patch_np == 255) and not np.all(patch_np == 0):
                    current_batch_images.append(Image.fromarray(patch_np))
                    current_batch_coords.append((r_idx, c_idx))
                    total_valid_patches_yielded += 1
                    
                    if len(current_batch_images) == processing_batch_size:
                        logger_yield.debug(f"Yielding batch of {len(current_batch_images)} images.")
                        yield current_batch_images, current_batch_coords
                        current_batch_images = []
                        current_batch_coords = []
            else:
                logger_yield.warning(f"Skipping invalid patch at ({r_idx}, {c_idx}) with shape {patch_np.shape} and dtype {patch_np.dtype}")

    if current_batch_images: # Yield any remaining patches
        logger_yield.debug(f"Yielding final batch of {len(current_batch_images)} images.")
        yield current_batch_images, current_batch_coords
    
    logger_yield.info(f"Finished yielding patches. Total valid patches yielded: {total_valid_patches_yielded}")
    if total_valid_patches_yielded == 0:
        logger_yield.warning("No valid patches were found in the Zarr store during batch yielding.")

def save_embeddings_to_zarr(embeddings: np.ndarray, output_path: str):
    logger_save = get_logger(__name__ + ".save_embeddings_to_zarr")
    logger_save.info(f"Saving {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]} to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Define chunks for potentially large arrays for better read performance later
    chunks = (1000, embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[0] > 1000 else True
    zarr.save_array(output_path, embeddings, chunks=chunks)
    logger_save.info("Embeddings saved successfully.")

def save_coordinates_to_zarr(coordinates: np.ndarray, output_path: str):
    logger_save_coords = get_logger(__name__ + ".save_coordinates_to_zarr")
    logger_save_coords.info(f"Saving {coordinates.shape[0]} patch coordinates to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    chunks = (1000, 2) if coordinates.ndim == 2 and coordinates.shape[0] > 1000 else True
    zarr.save_array(output_path, coordinates, chunks=chunks)
    logger_save_coords.info("Coordinates saved successfully.")

def plot_embeddings_locally(reduced_embeddings: np.ndarray, output_path: str, title: str = "MUSK Embeddings (UMAP Reduced)"):
    import matplotlib.pyplot as plt # Import here to keep other parts of script runnable if matplotlib not critical
    logger_plot = get_logger(__name__ + ".plot_embeddings_locally")
    logger_plot.info(f"Plotting {reduced_embeddings.shape[0]} embeddings to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.figure(figsize=(12, 10))
    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.3, s=2, cmap='viridis') # smaller points, alpha
    plt.title(title, fontsize=16)
    plt.xlabel("UMAP Component 1", fontsize=14)
    plt.ylabel("UMAP Component 2", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gca().set_aspect('equal', adjustable='datalim') # Preserve aspect ratio
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger_plot.info(f"Plot saved to {output_path}")
    except Exception as e:
        logger_plot.error(f"Error saving plot: {e}")
    finally:
        plt.close()


# --- Local MUSK Encoder Class ---
class MuskEncoderLocal:
    def __init__(self, model_path: str, device: torch.device):
        self.logger = get_logger(__name__ + ".MuskEncoderLocal")
        self.device = device
        self.logger.info(f"Initializing MUSK model from {model_path} on device: {self.device}")
        
        if not os.path.exists(model_path):
            self.logger.error(f"MUSK model file not found at {model_path}")
            raise FileNotFoundError(f"MUSK model file not found at {model_path}")
            
        self.musk_encoder = MUSK(model_path=model_path, use_flash_attention=False) # MUSK class should handle internal model loading
        # The MUSK class's encode_images method is expected to handle moving the model to its device
        # or ensure data is on the correct device. If not, we'd move self.musk_encoder.model to self.device here.
        # For now, assume MUSK class handles its own device placement internally or respects data's device.
        self.logger.info("MUSK model initialized.")
        if str(self.device) == "cuda":
             self.logger.info("CUDA available. Model operations will be on GPU.")
             # self.musk_encoder.model.to(self.device) # If MUSK class doesn't do this
        else:
             self.logger.info("CUDA not available or not selected. Model operations will be on CPU.")

    def encode_batch(self, pil_images_batch: List[Image.Image], inference_batch_size: int) -> np.ndarray:
        self.logger.debug(f"Encoding batch of {len(pil_images_batch)} images with inference_batch_size={inference_batch_size}.")
        
        # MUSK.encode_images expects a list of PIL Images and a batch_size for its internal batching.
        # It should also handle moving data to the appropriate device if the model is on GPU.
        image_embeddings_tensor_batch = self.musk_encoder.encode_images(
            pil_images_batch, 
            batch_size=inference_batch_size # This is MUSK's internal batching for the model
        )
        
        embeddings_np = image_embeddings_tensor_batch.detach().cpu().numpy()
        self.logger.debug(f"Batch encoding complete. Output shape: {embeddings_np.shape}")
        
        # Clean up (optional but good practice)
        del image_embeddings_tensor_batch
        # pil_images_batch is managed by the caller loop
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return embeddings_np

# --- Local UMAP Reduction ---
def perform_umap_local(embeddings: np.ndarray, n_components: int = 2, n_neighbors: int = 15, min_dist: float = 0.1, random_state: int = 42) -> np.ndarray:
    logger_umap = get_logger(__name__ + ".perform_umap_local")
    logger_umap.info(f"Performing UMAP to reduce to {n_components} dimensions on {embeddings.shape[0]} embeddings...")
    
    reducer = UMAP(
        n_components=n_components, 
        n_neighbors=n_neighbors, 
        min_dist=min_dist, 
        random_state=random_state, 
        verbose=True,
        # low_memory=True # Consider if memory becomes an issue with very large datasets
        # n_jobs=-1 # Use all available CPUs for UMAP if beneficial
    )
    reduced_embeddings = reducer.fit_transform(embeddings)
    logger_umap.info("UMAP reduction completed.")
    return reduced_embeddings

# --- Main Execution Logic ---
def main():
    logger.info("Starting local patch processing script.")
    logger.info(f"Processing patches from: {TILE_ZARR_PATH}")
    logger.info(f"MUSK model path: {MUSK_MODEL_PATH_LOCAL}")
    logger.info(f"Embeddings will be saved to: {EMBEDDINGS_ZARR_PATH}")
    logger.info(f"Coordinates will be saved to: {EMBEDDING_COORDS_ZARR_PATH}")
    logger.info(f"Using device: {DEVICE}")
    logger.info(f"Max patches to process: {'All' if MAX_TOTAL_PATCHES_TO_PROCESS == -1 else MAX_TOTAL_PATCHES_TO_PROCESS}")
    logger.info(f"Generator batch size (patches from Zarr): {PROCESSING_BATCH_SIZE_GENERATOR}")
    logger.info(f"MUSK inference batch size (internal to model): {BATCH_SIZE_MUSK_INFERENCE}")

    all_image_embeddings_list = []
    all_patch_coords_list = []
    
    patch_generator = yield_patch_batches(
        TILE_ZARR_PATH, 
        processing_batch_size=PROCESSING_BATCH_SIZE_GENERATOR, 
        max_total_patches_to_yield=MAX_TOTAL_PATCHES_TO_PROCESS
    )

    logger.info("Initializing MUSK encoder...")
    try:
        musk_encoder = MuskEncoderLocal(model_path=MUSK_MODEL_PATH_LOCAL, device=DEVICE)
    except FileNotFoundError as e:
        logger.error(f"Failed to initialize MuskEncoder: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An unexpected error occurred during MuskEncoder initialization: {e}")
        sys.exit(1)


    logger.info("Starting to process patch batches...")
    batches_processed = 0
    for pil_patches_batch, patch_coords_batch in tqdm(patch_generator, desc="Processing patch batches"):
        if not pil_patches_batch:
            logger.warning("Skipping empty patch batch from generator.")
            continue
        
        try:
            batch_embeddings_np = musk_encoder.encode_batch(pil_patches_batch, inference_batch_size=BATCH_SIZE_MUSK_INFERENCE)
            all_image_embeddings_list.append(batch_embeddings_np)
            all_patch_coords_list.extend(patch_coords_batch)
            batches_processed += 1
        except Exception as e:
            logger.error(f"Error encoding batch: {e}. Skipping this batch and exiting.")
            # Potentially log more details about the failing batch here if needed
            sys.exit(1) # Exit on first failed batch
        
        # Explicitly free memory from the processed PIL images batch
        del pil_patches_batch
        del batch_embeddings_np
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize() # Wait for CUDA ops to finish before freeing cache
            torch.cuda.empty_cache()


    if not all_image_embeddings_list:
        logger.error("No embeddings were generated. Exiting.")
        return

    logger.info(f"Concatenating embeddings from {batches_processed} batches...")
    try:
        image_embeddings_np = np.concatenate(all_image_embeddings_list, axis=0)
        patch_coords_np = np.array(all_patch_coords_list)
    except ValueError as e:
        logger.error(f"Error concatenating embeddings or coordinates: {e}. This might happen if not all batches had consistent embedding dimensions or if lists are empty.")
        return

    del all_image_embeddings_list # Free up memory
    del all_patch_coords_list
    gc.collect()


    logger.info(f"All batches processed. Total embeddings: {image_embeddings_np.shape[0]}, Coords: {patch_coords_np.shape[0]}")

    if image_embeddings_np.shape[0] == 0 or patch_coords_np.shape[0] == 0:
        logger.error("Resulting embeddings or coordinates array is empty. Cannot proceed.")
        return
    if image_embeddings_np.shape[0] != patch_coords_np.shape[0]:
        logger.error(f"Mismatch between number of embeddings ({image_embeddings_np.shape[0]}) and coordinates ({patch_coords_np.shape[0]}). Aborting.")
        return

    # Save Embeddings and Coordinates
    logger.info("Saving embeddings and coordinates...")
    save_embeddings_to_zarr(image_embeddings_np, EMBEDDINGS_ZARR_PATH)
    save_coordinates_to_zarr(patch_coords_np, EMBEDDING_COORDS_ZARR_PATH)

    # Perform UMAP
    logger.info("Performing UMAP reduction on all embeddings...")
    reduced_embeddings_umap = perform_umap_local(image_embeddings_np, n_components=2) # Default UMAP params
    logger.info(f"UMAP result shape: {reduced_embeddings_umap.shape}")

    # Plot Embeddings
    logger.info("Plotting UMAP embeddings...")
    plot_embeddings_locally(reduced_embeddings_umap, PLOT_OUTPUT_PATH, title="MUSK Embeddings (Local UMAP Reduced)")

    logger.info("Local patch processing script complete.")

if __name__ == "__main__":
    # Setup basic logging for the script execution
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Ensure required directories exist
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(EMBEDDINGS_ZARR_PATH), exist_ok=True) # For visium_data/

    logger.info(f"Executing main function from: {__file__}")
    main() 