import os
import sys
import json
import logging
import subprocess
import argparse
import shutil
import stat
import re

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

# --- Configuration ---
try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_script_dir, ".."))
except NameError:
    project_root = os.path.abspath(os.getcwd())
    logger.warning(f"__file__ not defined, assuming project root is current working directory: {project_root}")
    if os.path.basename(project_root) == "scripts" or os.path.basename(project_root) == "server_scripts":
        project_root = os.path.dirname(project_root)
        logger.info(f"Adjusted project root to: {project_root}")

# Add a file handler to the logger for this script's execution log
PIPELINE_LOG_DIR = os.path.join(project_root, "pipeline_logs")
os.makedirs(PIPELINE_LOG_DIR, exist_ok=True)
SCRIPT_EXECUTION_LOG_FILE = os.path.join(PIPELINE_LOG_DIR, f"{os.path.splitext(os.path.basename(__file__))[0]}.log")
file_handler = logging.FileHandler(SCRIPT_EXECUTION_LOG_FILE)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logging.getLogger().addHandler(file_handler) # Add to root logger to capture all logs from this script

# --- Script Paths & StarDist Config ---
DEFAULT_CROP_SCRIPT_PATH = os.path.join(project_root, "server_scripts", "perform_crop_for_stardist.py")
DEFAULT_STARIST_PYTHON_ENV_PATH = 'python'  # Use system Python or specify your conda env path
DEFAULT_STARDIST_MAIN_MAC_PATH = None  # Set this to your StarDist main.py script path, or use stardist CLI directly

# --- Directory & File Naming Config ---
DEFAULT_STARDIST_FINAL_OUTPUT_DIR = os.path.join(project_root, "visium_data", "stardist_outputs")
DEFAULT_TEMP_CROP_DIR = os.path.join(project_root, "visium_data", "temp_stardist_crops") # For the output of crop job / input of StarDist job

# --- LSF Defaults for Cropping Job ---
DEFAULT_BSUB_CROP_JOB_SCRIPT_DIR = os.path.join(project_root, "server_scripts", "stardist_job_scripts", "crop_scripts")
DEFAULT_BSUB_CROP_JOB_LOG_DIR = os.path.join(PIPELINE_LOG_DIR, "stardist_bsub_logs", "crop_logs")
DEFAULT_BSUB_CROP_QUEUE = "medium" # Example: a general CPU queue
DEFAULT_BSUB_CROP_MEMORY_MB = 16000 # Memory for cropping, adjust as needed

# --- LSF Defaults for StarDist Job ---
DEFAULT_BSUB_SD_JOB_SCRIPT_DIR = os.path.join(project_root, "server_scripts", "stardist_job_scripts", "stardist_scripts")
DEFAULT_BSUB_SD_JOB_LOG_DIR = os.path.join(PIPELINE_LOG_DIR, "stardist_bsub_logs", "stardist_logs")
DEFAULT_BSUB_SD_QUEUE = "gpu"
DEFAULT_BSUB_SD_MEMORY_MB = 16000

SUPPORTED_IMAGE_EXTENSIONS = [".tif", ".tiff", ".btf", ".svs"]

def expand_path(path: str) -> str:
    """Expands user directory and resolves to absolute path."""
    return os.path.abspath(os.path.expanduser(path))

def find_spatial_files(wsi_path: str) -> tuple[str | None, str | None]:
    """Finds corresponding tissue_positions.parquet and scalefactors_json.json files."""
    base, _ = os.path.splitext(wsi_path)
    tissue_pos_path = base + ".tissue_positions.parquet"
    scalefactors_path = base + ".scalefactors_json.json"

    if not os.path.exists(tissue_pos_path):
        logger.warning(f"Spatial file not found: {tissue_pos_path}")
        tissue_pos_path = None
    if not os.path.exists(scalefactors_path):
        logger.warning(f"Spatial file not found: {scalefactors_path}")
        scalefactors_path = None
    return tissue_pos_path, scalefactors_path

def generate_and_submit_crop_job(args, wsi_file_path: str, tissue_positions_file: str, scalefactors_file: str | None, output_temp_cropped_tiff_path: str) -> str | None:
    original_wsi_basename = os.path.splitext(os.path.basename(wsi_file_path))[0]
    job_name = f"crop_{original_wsi_basename[:25]}" # LSF job names often have length limits
    
    abs_crop_script_path = expand_path(args.crop_script_path)
    abs_wsi_file_path = expand_path(wsi_file_path)
    abs_tissue_positions_file = expand_path(tissue_positions_file)
    abs_scalefactors_file = expand_path(scalefactors_file) if scalefactors_file else "None" # Pass string "None" or handle in script
    abs_output_temp_cropped_tiff_path = expand_path(output_temp_cropped_tiff_path)

    job_script_dir = expand_path(args.bsub_crop_job_script_dir)
    job_log_dir = expand_path(args.bsub_crop_job_log_dir)
    os.makedirs(job_script_dir, exist_ok=True)
    os.makedirs(job_log_dir, exist_ok=True)

    job_script_filename = f"{job_name}_{os.urandom(4).hex()}.sh"
    job_script_path = os.path.join(job_script_dir, job_script_filename)
    bsub_log_out = os.path.join(job_log_dir, f"{job_name}.out")
    bsub_log_err = os.path.join(job_log_dir, f"{job_name}.err")

    python_executable = expand_path(args.stardist_python) # Assuming crop script uses same python for tifffile etc.

    scalefactors_arg = f"--scalefactors_path \"{abs_scalefactors_file}\"" if scalefactors_file else ""

    script_content = f"""#!/bin/bash
#BSUB -J {job_name}
#BSUB -o {bsub_log_out}
#BSUB -e {bsub_log_err}
#BSUB -q {args.bsub_crop_queue}
#BSUB -R "rusage[mem={args.bsub_crop_memory_mb}MB]"
#BSUB -M {args.bsub_crop_memory_mb}MB
#BSUB -n 1

export PYTHONUNBUFFERED=1
echo "Starting cropping job for {original_wsi_basename} on host $(hostname)"

COMMAND="{python_executable}" "{abs_crop_script_path}" \
    --wsi_path "{abs_wsi_file_path}" \
    --tissue_positions_path "{abs_tissue_positions_file}" \
    {scalefactors_arg} \
    --output_cropped_tiff_path "{abs_output_temp_cropped_tiff_path}"

echo "Executing: $COMMAND"
$COMMAND

CROP_EXIT_CODE=$?
if [ $CROP_EXIT_CODE -eq 0 ]; then
    echo "Cropping script completed successfully."
    if [ -f "{abs_output_temp_cropped_tiff_path}" ]; then
        echo "Cropped TIFF created at: {abs_output_temp_cropped_tiff_path}"
    else
        echo "Error: Cropped TIFF not found at {abs_output_temp_cropped_tiff_path} despite exit code 0."
        exit 1 # Propagate error
    fi
else
    echo "Error: Cropping script failed with exit code $CROP_EXIT_CODE."
    exit $CROP_EXIT_CODE
fi
echo "Cropping job finished for {original_wsi_basename}"
"""
    try:
        with open(job_script_path, "w") as f:
            f.write(script_content)
        os.chmod(job_script_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        logger.info(f"Generated crop job script: {job_script_path}")

        bsub_command = ["bsub", job_script_path]
        logger.info(f"Submitting crop job to LSF: {' '.join(bsub_command)}")
        process = subprocess.run(bsub_command, capture_output=True, text=True, check=False)
        
        if process.returncode == 0:
            match = re.search(r"Job <(\d+)> is submitted", process.stdout)
            if match:
                job_id = match.group(1)
                logger.info(f"Successfully submitted crop job {job_name} (LSF ID: {job_id}). Output: {process.stdout.strip()}")
                return job_id
            else:
                logger.error(f"Submitted crop job {job_name} but failed to parse LSF Job ID. bsub output: {process.stdout.strip()}")
                return None
        else:
            logger.error(f"Failed to submit crop job {job_name} to LSF. RC: {process.returncode}, stdout: {process.stdout.strip()}, stderr: {process.stderr.strip()}")
            return None

    except Exception as e:
        logger.error(f"Error during crop job script generation/submission for {original_wsi_basename}: {e}", exc_info=True)
        return None

def generate_and_submit_stardist_job(args, temp_cropped_tiff_path: str, original_wsi_basename: str, crop_job_id: str | None) -> bool:
    logger.info(f"Generating bsub job script for StarDist on (expected): {temp_cropped_tiff_path}")
    
    abs_stardist_python_env = expand_path(args.stardist_python)
    abs_stardist_main_script = expand_path(args.stardist_script)
    abs_final_output_dir = expand_path(args.final_stardist_output_dir)
    # This path is where the crop job *should* have placed the file.
    abs_temp_cropped_tiff_path = expand_path(temp_cropped_tiff_path)

    job_name = f"stardist_{original_wsi_basename[:20]}"
    
    job_script_dir = expand_path(args.bsub_sd_job_script_dir)
    job_log_dir = expand_path(args.bsub_sd_job_log_dir)
    os.makedirs(job_script_dir, exist_ok=True)
    os.makedirs(job_log_dir, exist_ok=True)

    job_script_filename = f"{job_name}_{os.urandom(4).hex()}.sh"
    job_script_path = os.path.join(job_script_dir, job_script_filename)
    bsub_log_out = os.path.join(job_log_dir, f"{job_name}.out")
    bsub_log_err = os.path.join(job_log_dir, f"{job_name}.err")

    expected_h5_output_at_temp = abs_temp_cropped_tiff_path + ".h5" # main_mac.py appends .h5
    final_h5_path = os.path.join(abs_final_output_dir, f"{original_wsi_basename}_stardist_segmentation.h5")

    dependency_directive = f"#BSUB -w \"ended({crop_job_id})\"" if crop_job_id else ""

    script_content = f"""#!/bin/bash
#BSUB -J {job_name}
{dependency_directive}
#BSUB -o {bsub_log_out}
#BSUB -e {bsub_log_err}
#BSUB -q {args.bsub_sd_queue}
#BSUB -R "rusage[mem={args.bsub_sd_memory_mb}MB]"
#BSUB -M {args.bsub_sd_memory_mb}MB
#BSUB -n 1
#BSUB -gpu "num=1:mode=exclusive_process"

export PYTHONUNBUFFERED=1
echo "Starting StarDist job for {original_wsi_basename} (dependent on crop job {crop_job_id if crop_job_id else 'N/A'}) on host $(hostname)"

# First, check if the input cropped TIFF exists (it should have been created by the crop job)
if [ ! -f "{abs_temp_cropped_tiff_path}" ]; then
    echo "Error: Input cropped TIFF not found at {abs_temp_cropped_tiff_path}. Crop job might have failed or file path is incorrect."
    exit 1
fi

# Run StarDist
"{abs_stardist_python_env}" "{abs_stardist_main_script}" --slidepath "{abs_temp_cropped_tiff_path}"
STARDIST_EXIT_CODE=$?

if [ $STARDIST_EXIT_CODE -eq 0 ]; then
    echo "StarDist completed successfully (exit code 0)."
    if [ -f "{expected_h5_output_at_temp}" ]; then
        echo "Found StarDist output: {expected_h5_output_at_temp}"
        mkdir -p "{os.path.dirname(final_h5_path)}"
        mv "{expected_h5_output_at_temp}" "{final_h5_path}"
        if [ $? -eq 0 ]; then
            echo "Successfully moved StarDist output to: {final_h5_path}"
            rm -f "{abs_temp_cropped_tiff_path}" # Clean up the temp cropped tiff
            echo "Cleaned up temporary cropped TIFF: {abs_temp_cropped_tiff_path}"
        else
            echo "Error: Failed to move StarDist output from {expected_h5_output_at_temp} to {final_h5_path}."
            exit 1
        fi
    else
        echo "Error: StarDist output .h5 file not found at expected location: {expected_h5_output_at_temp}"
        exit 1
    fi
else
    echo "Error: StarDist script failed with exit code $STARDIST_EXIT_CODE."
    # Do not delete abs_temp_cropped_tiff_path here, it might be needed for debugging StarDist failure
    exit $STARDIST_EXIT_CODE
fi
echo "StarDist job finished for {original_wsi_basename}"
"""
    try:
        with open(job_script_path, "w") as f:
            f.write(script_content)
        os.chmod(job_script_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        logger.info(f"Generated StarDist job script: {job_script_path}")

        bsub_command = ["bsub", job_script_path]
        logger.info(f"Submitting StarDist job to LSF: {' '.join(bsub_command)}")
        process = subprocess.run(bsub_command, capture_output=True, text=True, check=False)
        
        if process.returncode == 0:
            logger.info(f"Successfully submitted StarDist job {job_name}. Output: {process.stdout.strip()}")
            return True
        else:
            logger.error(f"Failed to submit StarDist job {job_name}. RC: {process.returncode}, stdout: {process.stdout.strip()}, stderr: {process.stderr.strip()}")
            return False

    except Exception as e:
        logger.error(f"Error during StarDist job script generation/submission for {original_wsi_basename}: {e}", exc_info=True)
        return False

def main():
    parser = argparse.ArgumentParser(description="Orchestrates cropping and StarDist segmentation for WSI files via LSF bsub.")
    parser.add_argument("input_path", type=str, help="Path to a single WSI file or a directory containing WSI files.")
    
    # --- Script paths ---
    parser.add_argument("--crop_script_path", type=str, default=DEFAULT_CROP_SCRIPT_PATH, help=f"Path to the Python script for WSI cropping. Default: {DEFAULT_CROP_SCRIPT_PATH}")
    parser.add_argument("--stardist_python", type=str, default=DEFAULT_STARIST_PYTHON_ENV_PATH, help=f"Path to StarDist Python interpreter. Default: {DEFAULT_STARIST_PYTHON_ENV_PATH}")
    parser.add_argument("--stardist_script", type=str, default=DEFAULT_STARDIST_MAIN_MAC_PATH, help=f"Path to StarDist main_mac.py script. Default: {DEFAULT_STARDIST_MAIN_MAC_PATH}")
    
    # --- Directory configurations ---
    parser.add_argument("--final_stardist_output_dir", type=str, default=DEFAULT_STARDIST_FINAL_OUTPUT_DIR, help=f"Directory for final StarDist .h5 outputs. Default: {DEFAULT_STARDIST_FINAL_OUTPUT_DIR}")
    parser.add_argument("--temp_crop_dir", type=str, default=DEFAULT_TEMP_CROP_DIR, help=f"Directory for temporary cropped TIFF images (output of crop job, input to StarDist job). Default: {DEFAULT_TEMP_CROP_DIR}")

    # --- LSF Cropping Job configurations ---
    crop_group = parser.add_argument_group("LSF Cropping Job Configuration")
    crop_group.add_argument("--bsub_crop_job_script_dir", type=str, default=DEFAULT_BSUB_CROP_JOB_SCRIPT_DIR, help=f"Dir for generated crop job .sh scripts. Default: {DEFAULT_BSUB_CROP_JOB_SCRIPT_DIR}")
    crop_group.add_argument("--bsub_crop_job_log_dir", type=str, default=DEFAULT_BSUB_CROP_JOB_LOG_DIR, help=f"Dir for LSF crop job .out/.err logs. Default: {DEFAULT_BSUB_CROP_JOB_LOG_DIR}")
    crop_group.add_argument("--bsub_crop_queue", type=str, default=DEFAULT_BSUB_CROP_QUEUE, help=f"LSF queue for crop jobs. Default: {DEFAULT_BSUB_CROP_QUEUE}")
    crop_group.add_argument("--bsub_crop_memory_mb", type=int, default=DEFAULT_BSUB_CROP_MEMORY_MB, help=f"Memory (MB) for LSF crop jobs. Default: {DEFAULT_BSUB_CROP_MEMORY_MB}")

    # --- LSF StarDist Job configurations ---
    sd_group = parser.add_argument_group("LSF StarDist Job Configuration")
    sd_group.add_argument("--bsub_sd_job_script_dir", type=str, default=DEFAULT_BSUB_SD_JOB_SCRIPT_DIR, help=f"Dir for generated StarDist job .sh scripts. Default: {DEFAULT_BSUB_SD_JOB_SCRIPT_DIR}")
    sd_group.add_argument("--bsub_sd_job_log_dir", type=str, default=DEFAULT_BSUB_SD_JOB_LOG_DIR, help=f"Dir for LSF StarDist job .out/.err logs. Default: {DEFAULT_BSUB_SD_JOB_LOG_DIR}")
    sd_group.add_argument("--bsub_sd_queue", type=str, default=DEFAULT_BSUB_SD_QUEUE, help=f"LSF queue for StarDist jobs. Default: {DEFAULT_BSUB_SD_QUEUE}")
    sd_group.add_argument("--bsub_sd_memory_mb", type=int, default=DEFAULT_BSUB_SD_MEMORY_MB, help=f"Memory (MB) for LSF StarDist jobs. Default: {DEFAULT_BSUB_SD_MEMORY_MB}")
    
    args = parser.parse_args()

    logger.info("Starting 2-stage StarDist pipeline: Crop job -> StarDist job (via LSF bsub).")
    for arg, value in vars(args).items(): logger.info(f"Argument --{arg}: {value}")

    # Ensure critical directories exist (expand paths for safety)
    os.makedirs(expand_path(args.final_stardist_output_dir), exist_ok=True)
    os.makedirs(expand_path(args.temp_crop_dir), exist_ok=True)
    os.makedirs(expand_path(args.bsub_crop_job_script_dir), exist_ok=True)
    os.makedirs(expand_path(args.bsub_crop_job_log_dir), exist_ok=True)
    os.makedirs(expand_path(args.bsub_sd_job_script_dir), exist_ok=True)
    os.makedirs(expand_path(args.bsub_sd_job_log_dir), exist_ok=True)

    input_files = []
    abs_input_path = expand_path(args.input_path)
    if os.path.isdir(abs_input_path):
        logger.info(f"Scanning directory for images: {abs_input_path}")
        for item in os.listdir(abs_input_path):
            if any(item.lower().endswith(ext) for ext in SUPPORTED_IMAGE_EXTENSIONS):
                input_files.append(os.path.join(abs_input_path, item))
    elif os.path.isfile(abs_input_path) and any(abs_input_path.lower().endswith(ext) for ext in SUPPORTED_IMAGE_EXTENSIONS):
        input_files.append(abs_input_path)
    else:
        logger.error(f"Input path {abs_input_path} is not a valid file/directory or no supported images found.")
        return

    if not input_files:
        logger.info("No supported image files found.")
        return
    logger.info(f"Found {len(input_files)} image(s) to process: {input_files}")

    successful_sd_submissions = 0
    failed_job_pairs = 0 # Counts WSI where either crop or SD submission (or both) failed

    for wsi_file_path in input_files:
        logger.info(f"--- Processing WSI: {os.path.basename(wsi_file_path)} ---")
        original_wsi_basename = os.path.splitext(os.path.basename(wsi_file_path))[0]
        
        tissue_positions_file, scalefactors_file = find_spatial_files(wsi_file_path)
        if not tissue_positions_file:
            logger.warning(f"Skipping {wsi_file_path}: missing corresponding .tissue_positions.parquet file.")
            failed_job_pairs += 1
            continue
        
        # Define the expected path for the temporary cropped TIFF
        # Add a unique suffix to avoid collisions if run multiple times before cleanup by job
        unique_suffix = os.urandom(4).hex()
        temp_cropped_tiff_name = f"{original_wsi_basename}_cropped_for_stardist_{unique_suffix}.tiff"
        temp_cropped_tiff_path = os.path.join(expand_path(args.temp_crop_dir), temp_cropped_tiff_name)

        logger.info(f"Submitting Stage 1: Cropping job for {original_wsi_basename}")
        crop_job_id = generate_and_submit_crop_job(
            args, wsi_file_path, tissue_positions_file, scalefactors_file, temp_cropped_tiff_path
        )

        if crop_job_id:
            logger.info(f"Successfully submitted crop job (ID: {crop_job_id}) for {original_wsi_basename}.")
            logger.info(f"Submitting Stage 2: StarDist job for {original_wsi_basename}, dependent on crop job {crop_job_id}.")
            sd_submission_success = generate_and_submit_stardist_job(
                args, temp_cropped_tiff_path, original_wsi_basename, crop_job_id
            )
            if sd_submission_success:
                successful_sd_submissions += 1
                logger.info(f"Successfully submitted dependent StarDist job for {original_wsi_basename}.")
            else:
                failed_job_pairs += 1
                logger.error(f"Failed to submit dependent StarDist job for {original_wsi_basename} (crop job ID was {crop_job_id}).")
        else:
            failed_job_pairs += 1
            logger.error(f"Failed to submit crop job or parse LSF ID for {original_wsi_basename}. StarDist job will not be submitted.")
        
        logger.info(f"--- Finished submission attempt for WSI: {os.path.basename(wsi_file_path)} ---")

    logger.info("StarDist pipeline job submission process finished.")
    logger.info(f"Total StarDist jobs successfully submitted: {successful_sd_submissions}")
    logger.info(f"Total WSIs with failed job submission (either crop or StarDist stage): {failed_job_pairs}")

if __name__ == "__main__":
    main() 