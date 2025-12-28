import modal
import os
import sys
import gc
import logging
import numpy as np
import zarr
import torch
from PIL import Image
from tqdm import tqdm
from typing import List, Tuple, Iterator, Optional
import typer
from umap import UMAP 
import matplotlib.pyplot as plt
from io import BytesIO

# Project root for local imports
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

app = modal.App(name="musk-patch-processor-v2")

# Modal image with MUSK dependencies
# NOTE: This requires musk_environment_requirements.txt and models/ directory from TissueLab Model Zoo
musk_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1", "libglib2.0-0", "libsm6", "libxext6", "ffmpeg")
    .pip_install_from_requirements(os.path.join(project_root, "musk_environment_requirements.txt"))
    .env({"PYTHONPATH": "/root", "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"})
    .add_local_dir(os.path.join(project_root, "models"), remote_path="/root/models")
    .add_local_file(os.path.join(project_root, "models", "checkpoints", "model.safetensors"), remote_path="/root/model.safetensors")
)

MUSK_MODEL_PATH_IN_CONTAINER = "/root/model.safetensors"
DEVICE = "cuda"

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    return logger

def yield_patch_batches(zarr_path: str, processing_batch_size: int, max_total_patches_to_yield: int = -1) -> Iterator[Tuple[List[Image.Image], List[Tuple[int, int]]]]:
    logger = get_logger(__name__ + ".yield_patch_batches")
    logger.info(f"Starting to yield patch batches from: {zarr_path}")
    if not os.path.exists(zarr_path):
        logger.error(f"Zarr tile store not found at {zarr_path}.")
        raise FileNotFoundError(f"Zarr tile store not found at {zarr_path}")

    z_array = zarr.open(zarr_path, mode='r')
    current_batch_images = []
    current_batch_coords = []
    total_valid_patches_yielded = 0

    for r_idx in range(z_array.shape[0]):
        for c_idx in range(z_array.shape[1]):
            if max_total_patches_to_yield > 0 and total_valid_patches_yielded >= max_total_patches_to_yield:
                logger.info(f"Reached max_total_patches_to_yield ({max_total_patches_to_yield}). Stopping patch yielding.")
                if current_batch_images:
                    yield current_batch_images, current_batch_coords
                return

            patch_np = z_array[r_idx, c_idx, :, :, :]
            if patch_np.shape == (224, 224, 3) and patch_np.dtype == np.uint8:
                if not np.all(patch_np == 255) and not np.all(patch_np == 0):
                    current_batch_images.append(Image.fromarray(patch_np))
                    current_batch_coords.append((r_idx, c_idx))
                    total_valid_patches_yielded += 1
                    
                    if len(current_batch_images) == processing_batch_size:
                        logger.debug(f"Yielding batch of {len(current_batch_images)} images.")
                        yield current_batch_images, current_batch_coords
                        current_batch_images = []
                        current_batch_coords = []
            else:
                logger.warning(f"Skipping invalid patch at ({r_idx}, {c_idx}) with shape {patch_np.shape} and dtype {patch_np.dtype}")

    if current_batch_images:
        logger.debug(f"Yielding final batch of {len(current_batch_images)} images.")
        yield current_batch_images, current_batch_coords
    
    logger.info(f"Finished yielding patches. Total valid patches yielded: {total_valid_patches_yielded}")
    if total_valid_patches_yielded == 0:
        logger.warning("No valid patches were found in the Zarr store during batch yielding.")

def save_embeddings_to_zarr(embeddings: np.ndarray, output_path: str):
    logger = get_logger(__name__ + ".save_embeddings_to_zarr")
    logger.info(f"Saving {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]} to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    zarr.save_array(output_path, embeddings, chunks=(1000, embeddings.shape[1] if embeddings.ndim > 1 else None))
    logger.info("Embeddings saved successfully.")

def save_coordinates_to_zarr(coordinates: np.ndarray, output_path: str):
    logger = get_logger(__name__ + ".save_coordinates_to_zarr")
    logger.info(f"Saving {coordinates.shape[0]} patch coordinates to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    zarr.save_array(output_path, coordinates, chunks=(coordinates.shape[0] if coordinates.ndim > 1 else 1000, 2 if coordinates.ndim > 1 else None))
    logger.info("Coordinates saved successfully.")

def plot_embeddings(reduced_embeddings: np.ndarray, output_path: str, title: str = "MUSK Embeddings (UMAP Reduced)"):
    logger = get_logger(__name__ + ".plot_embeddings")
    logger.info(f"Plotting {reduced_embeddings.shape[0]} embeddings to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(10, 8))
    plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.5, s=5)
    plt.title(title)
    plt.xlabel("UMAP Component 1")
    plt.ylabel("UMAP Component 2")
    plt.grid(True)
    plt.savefig(output_path)
    logger.info(f"Plot saved to {output_path}")

# --- Modal Functions ---

# Use a class to load the model only once per container startup
@app.cls(
    image=musk_image,
    gpu="a100", # Requesting an A100 GPU with 40GB VRAM
    memory=20480, # System RAM for potentially larger batches of image data (20GB)
    timeout=1200, # Increased timeout to 20 minutes for potentially larger generator batches
    max_containers=5 # Renamed from concurrency_limit
)
class MuskEncoder:
    @modal.enter()
    def load_model(self):
        import torch # Ensure torch is imported here for CUDA checks
        from models.musk_for_embedding import MUSK
        import logging

        self.logger_modal = logging.getLogger("MuskEncoder_modal")
        logging.basicConfig(level=logging.INFO) # Ensure logging is configured

        self.logger_modal.info(f"MuskEncoder: Initializing MUSK model from {MUSK_MODEL_PATH_IN_CONTAINER}.")
        self.musk_encoder = MUSK(model_path=MUSK_MODEL_PATH_IN_CONTAINER)
        self.logger_modal.info("MuskEncoder: MUSK model initialized and loaded.")
        if torch.cuda.is_available():
            self.logger_modal.info(f"MuskEncoder: CUDA available. Model hopefully on GPU.")
        else:
            self.logger_modal.warning("MuskEncoder: CUDA NOT available. Model will run on CPU.")

    @modal.method()
    def encode_batch(self, pil_patches_batch_bytes: List[bytes], inference_batch_size: int) -> np.ndarray:
        import numpy as np
        from PIL import Image
        from io import BytesIO
        import torch # For torch.cuda.empty_cache()
        import gc

        self.logger_modal.info(f"MuskEncoder: Decoding {len(pil_patches_batch_bytes)} images from bytes.")
        # Potentially large list of PIL images, ensure this is manageable for system RAM
        pil_images = [Image.open(BytesIO(img_bytes)).convert("RGB") for img_bytes in pil_patches_batch_bytes]
        
        self.logger_modal.info(f"MuskEncoder: Encoding batch of {len(pil_images)} images with inference_batch_size={inference_batch_size}.")
        image_embeddings_tensor_batch = self.musk_encoder.encode_images(pil_images, batch_size=inference_batch_size)
        embeddings_np = image_embeddings_tensor_batch.detach().cpu().numpy()
        self.logger_modal.info(f"MuskEncoder: Batch encoding complete. Output shape: {embeddings_np.shape}")
        
        # Explicitly clean up to free GPU memory in the Modal worker
        # We don't delete self.musk_encoder as it's loaded once per class instance
        del image_embeddings_tensor_batch
        del pil_images # Free system memory from PIL images
        gc.collect() # Run garbage collection for system memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return embeddings_np

@app.function(
    image=musk_image, 
    memory=8192, # 8GB, UMAP might need a bit for large datasets
    timeout=900 # 15 minutes
)
def perform_umap_modal(embeddings: np.ndarray, n_components: int = 2, n_neighbors: int = 15, min_dist: float = 0.1, random_state: int = 42) -> np.ndarray:
    import umap # Ensure UMAP is imported here
    import logging
    logger_modal = logging.getLogger("perform_umap_modal")
    logging.basicConfig(level=logging.INFO)

    logger_modal.info(f"Modal: Performing UMAP to reduce to {n_components} dimensions on {embeddings.shape[0]} embeddings...")
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state, verbose=True)
    reduced_embeddings = reducer.fit_transform(embeddings)
    logger_modal.info("Modal: UMAP completed.")
    return reduced_embeddings

# --- Main Execution Logic (using Modal) ---
@app.local_entrypoint()
async def main(
    tile_zarr_path: str = typer.Option(..., help="Path to the input tiled Zarr store."),
    embeddings_zarr_path: str = typer.Option(..., help="Path to save the output embeddings Zarr file."),
    embedding_coords_zarr_path: str = typer.Option(..., help="Path to save the output coordinates Zarr file."),
    plot_output_path: str = typer.Option(..., help="Path to save the output UMAP plot."),
    processing_batch_size_generator: int = typer.Option(16, help="Number of images per Modal map task."),
    batch_size_musk_inference: int = typer.Option(4, help="Internal batch size for the MUSK model."),
    max_total_patches_to_process: int = typer.Option(-1, help="Maximum number of patches to process. -1 for all.")
):
    logger = get_logger(__name__ + ".main")
    logger.info(f"Starting Modal patch processing script.")
    logger.info(f"Local: Processing patches from: {tile_zarr_path}")
    logger.info(f"Local: Max patches to process: {max_total_patches_to_process}")
    logger.info(f"Local: Generator batch size: {processing_batch_size_generator}")
    logger.info(f"Modal: MUSK inference batch size: {batch_size_musk_inference}")

    all_image_embeddings_list = []
    all_patch_coords_list = []
    
    patch_generator = yield_patch_batches(
        tile_zarr_path, 
        processing_batch_size=processing_batch_size_generator, 
        max_total_patches_to_yield=max_total_patches_to_process
    )

    logger.info(f"Local: Starting to dispatch encoding tasks to Modal...")

    # Collect all data for .map()
    all_image_bytes_for_map = []
    all_patch_coords_from_generator = []

    for pil_patches_batch, patch_coords_batch in tqdm(patch_generator, desc="Local: Preparing batches for Modal .map()"):
        if not pil_patches_batch:
            logger.warning(f"Local: Skipping empty patch batch during map preparation.")
            continue
        
        current_batch_bytes = []
        for img in pil_patches_batch:
            buf = BytesIO()
            img.save(buf, format="PNG")
            current_batch_bytes.append(buf.getvalue())
        
        all_image_bytes_for_map.append(current_batch_bytes)
        all_patch_coords_from_generator.extend(patch_coords_batch)
        
        # Explicitly clear local batch data to save memory if generator yields large lists
        del pil_patches_batch
        del current_batch_bytes
        gc.collect()

    if not all_image_bytes_for_map:
        logger.error("Local: No patch data collected for Modal .map(). Exiting.")
        print("No patches prepared for Modal. Exiting.")
        return

    logger.info(f"Local: Collected {len(all_image_bytes_for_map)} batches for Modal .map(), total {len(all_patch_coords_from_generator)} patches.")

    musk_encoder_modal = MuskEncoder() # Instantiate the Modal class

    # Prepare arguments for .map(). Each element in map_args will be arguments for one call to encode_batch.
    # The encode_batch method expects (pil_patches_batch_bytes, inference_batch_size)
    map_args = [(batch_bytes, batch_size_musk_inference) for batch_bytes in all_image_bytes_for_map]

    logger.info(f"Local: Dispatching {len(map_args)} tasks to Modal via .map()...")
    # Use .map() for parallel execution. This returns a list of results in order.
    # Note: .map() implicitly waits for all tasks to complete.
    # results_from_map = list(musk_encoder_modal.encode_batch.map(map_args, order_outputs=True))

    # Use .map.aio() within an async function
    results_from_map_raw = []
    # The order_outputs=True argument for map.aio is not standard;
    # map.aio inherently preserves order when results are collected into a list after awaiting all.
    # For .starmap.aio (if arguments are tuples), or direct iteration, order is preserved.
    async for result in musk_encoder_modal.encode_batch.starmap.aio(map_args):
        results_from_map_raw.append(result)
    
    logger.info(f"Local: Received {len(results_from_map_raw)} results from Modal .map.aio().")

    # Concatenate results
    all_image_embeddings_list = [res for res in results_from_map_raw if res is not None] # Filter Nones if any task failed
    # The patch_coords_list should correspond to the successfully processed embeddings
    # This assumes that if a map task fails and returns None (or raises an exception that map handles by returning None),
    # we should exclude its coordinates. For simplicity here, we assume all map tasks succeed or errors are handled such
    # that results_from_map aligns with the order of all_patch_coords_from_generator if no Nones.
    # If strict alignment is needed with potential failures, a more robust result handling is required.

    if not all_image_embeddings_list:
        logger.error("Local: No embeddings were returned from Modal .map() tasks.")
        print("No embeddings returned. Exiting.")
        return

    image_embeddings_np = np.concatenate(all_image_embeddings_list, axis=0)
    patch_coords_np = np.array(all_patch_coords_from_generator)

    logger.info(f"Local: All batches processed by Modal. Total embeddings: {image_embeddings_np.shape[0]}, Coords: {patch_coords_np.shape[0]}")

    # 3. Save Embeddings and Coordinates (Locally)
    logger.info("Local: Saving embeddings and coordinates locally...")
    save_embeddings_to_zarr(image_embeddings_np, embeddings_zarr_path)
    save_coordinates_to_zarr(patch_coords_np, embedding_coords_zarr_path)

    # 4. Perform UMAP (Remotely via Modal)
    logger.info("Local: Sending all embeddings to Modal for UMAP reduction...")
    reduced_embeddings_umap = perform_umap_modal.remote(image_embeddings_np, n_components=2)
    logger.info(f"Local: UMAP result received from Modal. Shape: {reduced_embeddings_umap.shape}")

    # 5. Plot Embeddings (Locally)
    logger.info("Local: Plotting UMAP embeddings locally...")
    plot_embeddings(reduced_embeddings_umap, plot_output_path, title="MUSK Embeddings (Modal UMAP Reduced)")

    logger.info("Modal patch processing complete.")

if __name__ == "__main__":
    # For running the script: `modal run scripts/modal_process_patches.py`
    # This will execute the `main` function defined with `@stub.local_entrypoint()`.
    # No need for stub.serve() if it's a script you run on demand.
    # If you just run `python scripts/modal_process_patches.py`, it won't run in Modal context correctly.
    # The typical way to run a Modal script is `modal run <filename>.py`
    # stub.run(main()) # This is one way to run it for local testing if main wasn't an async def
    # For async def main with local_entrypoint, `modal run ...` is the way.
    # If you want to make `python script.py` work with modal, you can do:
    if app.is_inside(): # True if running inside a Modal container already (e.g. a modal function calls another)
        pass # Normal execution if already in Modal context
    else:
        typer.run(main)
    # To make it runnable with `python your_script.py` that then launches modal:
    # modal.runner.run_stub(stub) # This would try to run all functions if not scoped.
    # Best to stick to `modal run scripts/modal_process_patches.py`
    # For local_entrypoint, it should be invokable via `modal run <script_name>.py`
    # If you want a simple `python script.py` execution to trigger the Modal run:
    if __name__ == "__main__" and not app.is_inside():
        # This block is for when you want `python your_script.py` to trigger the modal run.
        # However, the standard is `modal run your_script.py`, which is what the typer integration supports.
        # The typer.run(main) call allows `python scripts/modal_process_patches.py --help` to work locally.
        pass 