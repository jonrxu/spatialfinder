#!/bin/bash

# --- BEGIN SCRIPT CONFIGURATION ---

# --- Argument Parsing ---
function usage() {
    echo "Usage: $0 [--cleanup] [--data-type <visium|xenium>] <relative_path_to_cropped_tiff>"
    echo "Submits a StarDist segmentation job to the LSF cluster."
    echo ""
    echo "Arguments:"
    echo "  <relative_path_to_cropped_tiff>      Relative path to the input cropped TIFF image, from the base input directory."
    echo ""
    echo "Options:"
    echo "  --cleanup                   Optional. If set, deletes the input cropped TIFF upon successful completion of the job."
    echo "  --data-type <visium|xenium> Optional. Specifies the data source (visium or xenium). Defaults to 'visium'. This only affects input/output paths."
    echo "  -h, --help                  Display this help message."
}

CLEANUP_INPUT_CROPPED_TIFF="no"
INPUT_CROPPED_TIFF_RELATIVE_PATH=""
DATA_TYPE="visium" # Default to visium

# Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --cleanup) CLEANUP_INPUT_CROPPED_TIFF="yes"; shift ;;
        --data-type)
            if [ -n "$2" ]; then
                case "$2" in
                    visium|xenium) DATA_TYPE="$2"; shift 2 ;;
                    *) echo "Error: Invalid value for --data-type. Must be 'visium' or 'xenium'." >&2; usage; exit 1 ;;
                esac
            else
                echo "Error: --data-type requires a value." >&2
                usage
                exit 1
            fi
            ;;
        -h|--help) usage; exit 0 ;;
        *)
            if [ -z "${INPUT_CROPPED_TIFF_RELATIVE_PATH}" ]; then
                INPUT_CROPPED_TIFF_RELATIVE_PATH="$1"
            else
                echo "Error: Unexpected argument: $1"
                usage
                exit 1
            fi
            shift ;;
    esac
done

# Validate that the input TIFF path was provided
if [ -z "${INPUT_CROPPED_TIFF_RELATIVE_PATH}" ]; then
    echo "Error: Input TIFF file path is required."
    usage
    exit 1
fi

# --- Input Configuration ---
# IMPORTANT: Update these paths for your system
SCRIPT_DIR=$(cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# Base directory for cropped TIFF input images
INPUT_BASE_DIR="${INPUT_BASE_DIR:-${PROJECT_ROOT}/outputs/stardist_crops}"
# Directory for the final StarDist .h5 segmentation file
FINAL_H5_OUTPUT_DIR="${FINAL_H5_OUTPUT_DIR:-${PROJECT_ROOT}/outputs/stardist_outputs}"

if [ "${DATA_TYPE}" == "xenium" ]; then
    INPUT_BASE_DIR="${XENIUM_INPUT_BASE_DIR:-${PROJECT_ROOT}/xenium_data/stardist_crops}"
    FINAL_H5_OUTPUT_DIR="${XENIUM_OUTPUT_DIR:-${PROJECT_ROOT}/xenium_data/stardist_outputs}"
fi

INPUT_CROPPED_TIFF_ABS_PATH="${INPUT_BASE_DIR}/${INPUT_CROPPED_TIFF_RELATIVE_PATH}"

# --- Conda Configuration for LSF Job ---
# IMPORTANT: Update these for your system
CONDA_BASE_PATH="${CONDA_BASE_PATH:-$HOME/miniconda3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-spatialfinder}"

# Path to your StarDist Python environment
PYTHON_EXEC_PATH="${CONDA_BASE_PATH}/envs/${CONDA_ENV_NAME}/bin/python"

# Path to the StarDist main script
# Option 1: Use the stardist CLI directly (recommended)
# Option 2: Set STARDIST_MAIN_SCRIPT_PATH to your custom script path
STARDIST_MAIN_SCRIPT_PATH="${STARDIST_MAIN_SCRIPT_PATH:-}"  # Leave empty to use stardist CLI

# --- LSF Job Configuration for StarDist ---
# IMPORTANT: Update queue names for your HPC system
BSUB_SD_JOB_SCRIPT_DIR="${PROJECT_ROOT}/server_scripts/stardist_job_scripts/stardist_scripts_prod"
BSUB_SD_JOB_LOG_DIR="${PROJECT_ROOT}/pipeline_logs/stardist_bsub_logs/stardist_logs_prod"
BSUB_SD_QUEUE="${BSUB_SD_QUEUE:-gpu}"
BSUB_SD_MEMORY_MB="${BSUB_SD_MEMORY_MB:-64000}"
BSUB_GPU_OPTIONS="${BSUB_GPU_OPTIONS:-#BSUB -gpu \"num=1:mode=shared:gmem=32000\"}"

# --- END SCRIPT CONFIGURATION ---

# Ensure directories exist
mkdir -p "${FINAL_H5_OUTPUT_DIR}"
mkdir -p "${BSUB_SD_JOB_SCRIPT_DIR}"
mkdir -p "${BSUB_SD_JOB_LOG_DIR}"

# Derive names
# Extract a base name from the input cropped tiff, removing known prefixes/suffixes
original_input_basename=$(basename "${INPUT_CROPPED_TIFF_ABS_PATH}")
# The logic for deriving job name is simplified for production.
# It's based on the direct filename.
base_for_job_name=${original_input_basename%_cropped.tiff} # Remove suffix

# Ensure base_for_job_name is not empty before attempting to shorten it for job_name
if [ -z "${base_for_job_name}" ]; then
    echo "Warning: Could not derive a base name from ${original_input_basename}. Using a generic job name prefix." >&2
    job_name_prefix="sd_job_unknown"
else
    # A more robust prefix for production jobs
    job_name_prefix="sd_job_$(echo "${base_for_job_name}" | cut -c1-20)"
fi
job_name="${job_name_prefix}" # Shortened job name

job_script_filename="${job_name}_$(date +%s)_$(openssl rand -hex 2).sh"
job_script_path="${BSUB_SD_JOB_SCRIPT_DIR}/${job_script_filename}"
bsub_log_out="${BSUB_SD_JOB_LOG_DIR}/${job_name}.out"
bsub_log_err="${BSUB_SD_JOB_LOG_DIR}/${job_name}.err"

# StarDist typically outputs its .h5 file in the same directory as the input image,
# with '.h5' appended to the input image's filename.
expected_h5_output_at_input_location="${INPUT_CROPPED_TIFF_ABS_PATH}.h5"
# Change naming scheme to be based on the original tiff filename
original_basename=$(basename "${INPUT_CROPPED_TIFF_ABS_PATH}")
final_h5_path="${FINAL_H5_OUTPUT_DIR}/${original_basename}.h5"

cleanup_command_str=""
if [ "${CLEANUP_INPUT_CROPPED_TIFF}" == "yes" ]; then
    cleanup_command_str="rm -f \"${INPUT_CROPPED_TIFF_ABS_PATH}\" # Clean up the input cropped tiff\necho \"Cleaned up input cropped TIFF: ${INPUT_CROPPED_TIFF_ABS_PATH}\""
fi

# Extract the directory where the main StarDist script is located
STARDIST_SCRIPT_DIR=$(dirname "${STARDIST_MAIN_SCRIPT_PATH}")

# Create the .sh script content that will be submitted to LSF
script_content=$(cat <<EOF
#!/bin/bash
#BSUB -J ${job_name}
#BSUB -o ${bsub_log_out}
#BSUB -e ${bsub_log_err}
#BSUB -q ${BSUB_SD_QUEUE}
# Request CPU memory (in MB). Both -M and rusage are included for robustness on LSF.
# The value comes from BSUB_SD_MEMORY_MB defined in the outer script.
#BSUB -M ${BSUB_SD_MEMORY_MB}
#BSUB -R "rusage[mem=${BSUB_SD_MEMORY_MB}]"
${BSUB_GPU_OPTIONS}

# Set the working directory to the location of the main python script.
# This is crucial for the script to find its local helper modules (e.g., nuc_seg_mac.py).
echo "Setting working directory to: ${STARDIST_SCRIPT_DIR}"
cd "${STARDIST_SCRIPT_DIR}" || { echo "Failed to cd to ${STARDIST_SCRIPT_DIR}"; exit 1; }

# Load the specific cuda and cuDNN modules required by TensorFlow
module load cuda/11.8
module load cuDNN/11.8

# Run nvidia-smi to confirm the GPU is visible
nvidia-smi

# Set environment variables to prevent multiprocessing deadlocks.
# This is crucial for libraries like PyTorch and NumPy when using multiple workers.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

echo "Starting StarDist job for ${base_for_job_name} on host \$(hostname)"
echo "Input Cropped TIFF: ${INPUT_CROPPED_TIFF_ABS_PATH}"
echo "Expected StarDist .h5 output (temp): ${expected_h5_output_at_input_location}"
echo "Final .h5 output (target): ${final_h5_path}"

# First, check if the input cropped TIFF exists
if [ ! -f "${INPUT_CROPPED_TIFF_ABS_PATH}" ]; then
    echo "Error: Input cropped TIFF not found at ${INPUT_CROPPED_TIFF_ABS_PATH}."
    exit 1
fi

# --- Correctly setup the environment by activating Conda ---
echo "Initializing Conda..."
# The 'source' command is essential for modifying the current shell's environment
# We assume the user running the script has a bash-compatible shell.
# shellcheck disable=SC1091
source "${CONDA_BASE_PATH}/etc/profile.d/conda.sh"
if [ \$? -ne 0 ]; then
    echo "Error: Failed to source conda.sh. Check CONDA_BASE_PATH: ${CONDA_BASE_PATH}"
    exit 1
fi

echo "Activating Conda environment: ${CONDA_ENV_NAME}..."
conda activate "${CONDA_ENV_NAME}"
if [ \$? -ne 0 ]; then
    echo "Error: Failed to activate conda environment '\${CONDA_ENV_NAME}'."
    exit 1
fi
echo "Conda environment activated. Python is now \$(which python)"

# This is the crucial step. We PREPEND the conda environment's library path
# to the existing LD_LIBRARY_PATH, rather than overwriting it. This ensures 
# that the libraries from the loaded modules (CUDA, cuDNN) remain accessible.
export LD_LIBRARY_PATH="\${CONDA_PREFIX}/lib:\$LD_LIBRARY_PATH"
echo "Corrected LD_LIBRARY_PATH (conda libs prepended): \$LD_LIBRARY_PATH" # For debugging

# --- CRITICAL FIX for FIPS/Offline HPC Environment ---
# Force transformers to run in offline mode. This prevents it from making
# any network calls that would trigger FIPS or fail due to lack of internet.
# This requires the model ('vinid/plip') to be pre-cached.
export TRANSFORMERS_OFFLINE=1

# Run StarDist. With the conda env active and a sanitized library path,
# this should now work correctly.
echo "Executing: python \"${STARDIST_MAIN_SCRIPT_PATH}\" --slidepath \"${INPUT_CROPPED_TIFF_ABS_PATH}\""
python "${STARDIST_MAIN_SCRIPT_PATH}" --slidepath "${INPUT_CROPPED_TIFF_ABS_PATH}"
STARDIST_EXIT_CODE=\$? # Capture exit code

if [ "\${STARDIST_EXIT_CODE}" -eq 0 ] && [ -f "${expected_h5_output_at_input_location}" ]; then
    echo "StarDist script execution completed successfully (exit code 0) and output file found."
    # Check if the expected .h5 file was created by StarDist
    # if [ -f "${expected_h5_output_at_input_location}" ]; then
        echo "Found StarDist output: ${expected_h5_output_at_input_location}"
        # Ensure final output directory exists (it might be different from where job runs)
        mkdir -p "${FINAL_H5_OUTPUT_DIR}"
        mv "${expected_h5_output_at_input_location}" "${final_h5_path}"
        if [ \$? -eq 0 ]; then
            echo "Successfully moved StarDist output to: ${final_h5_path}"
            ${cleanup_command_str}
        else
            echo "Error: Failed to move StarDist output from '${expected_h5_output_at_input_location}' to '${final_h5_path}'."
            exit 1 # Indicate failure in post-processing
        fi
    # else
    #     echo "Error: StarDist output .h5 file not found at expected location: ${expected_h5_output_at_input_location}"
    #     exit 1 # Ind
    icate StarDist did not produce output as expected
    # fi
else
    # Determine the appropriate error message and exit code
    if [ "\${STARDIST_EXIT_CODE}" -ne 0 ]; then
        echo "Error: StarDist script execution failed with exit code \${STARDIST_EXIT_CODE}."
        EXIT_CODE=\${STARDIST_EXIT_CODE}
    elif [ ! -f "${expected_h5_output_at_input_location}" ]; then
        echo "Error: StarDist script completed with exit code 0, but output .h5 file not found at expected location: ${expected_h5_output_at_input_location}"
        EXIT_CODE=1 # Force exit code 1 for missing file
    else
        echo "An unexpected error occurred during StarDist job processing."
        EXIT_CODE=1
    fi
    # Do not delete INPUT_CROPPED_TIFF_ABS_PATH here, as it might be needed for debugging
    exit \${EXIT_CODE}
fi
echo "StarDist job finished for ${base_for_job_name}"
EOF
)

# Write the inner job script
echo "${script_content}" > "${job_script_path}"
chmod +x "${job_script_path}"

echo "--------------------------------------------------------------------"
echo "Generated StarDist Test Job Script: ${job_script_path}"
echo "Review its contents before submission."
echo "--------------------------------------------------------------------"

# Automatically submit the job:
echo "Submitting job to LSF: bsub < \"${job_script_path}\""
submission_output=$(bsub < "${job_script_path}" 2>&1)
submission_exit_code=$?

if [ ${submission_exit_code} -eq 0 ]; then
    echo "Successfully submitted StarDist test job ${job_name} to LSF."
    # Try to parse Job ID. Example bsub output: "Job <12345> is submitted to default queue <gpu_queue>."
    job_id=$(echo "${submission_output}" | grep -oP 'Job <\K[0-9]+(?=> is submitted to)')
    if [ -n "${job_id}" ]; then
        echo "LSF Job ID: ${job_id}"
    else
        echo "Could not parse Job ID from bsub output. Full output:"
        echo "${submission_output}"
    fi
else
    echo "Failed to submit StarDist test job ${job_name} to LSF. Exit code: ${submission_exit_code}"
    echo "BSUB output:"
    echo "${submission_output}"
fi
