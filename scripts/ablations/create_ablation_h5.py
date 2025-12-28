import h5py
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timedelta
import argparse

def delete_classification_node(h5_path):
    """Deletes the ClassificationNode group from an H5 file."""
    try:
        with h5py.File(h5_path, 'a') as f:
            if 'ClassificationNode' in f:
                del f['ClassificationNode']
                print(f"  - Deleted ClassificationNode from {os.path.basename(h5_path)}")
    except Exception as e:
        print(f"  - WARNING: Could not delete ClassificationNode from {os.path.basename(h5_path)}. Error: {e}")

def update_user_annotations(h5_path, new_annotations_dict):
    """
    Helper function to update the user_annotation group in an H5 file.
    It overwrites nuclei_annotations and recalculates class_counts.
    """
    # Recalculate class_counts from the new annotations
    class_counts = Counter(ann['cell_class'] for ann in new_annotations_dict.values())
    
    # Convert to JSON strings
    annotations_json = json.dumps(new_annotations_dict, indent=2)
    counts_json = json.dumps(dict(class_counts))

    with h5py.File(h5_path, 'a') as f:
        # Check if datasets exist and delete them to overwrite
        if 'nuclei_annotations' in f['/user_annotation']:
            del f['/user_annotation/nuclei_annotations']
        if 'class_counts' in f['/user_annotation']:
            del f['/user_annotation/class_counts']
            
        # Create new datasets with UTF-8 encoding
        f.create_dataset('/user_annotation/nuclei_annotations', data=annotations_json.encode('utf-8'))
        f.create_dataset('/user_annotation/class_counts', data=counts_json.encode('utf-8'))

def create_time_based_ablation_files(original_h5_path, output_dir, time_intervals_minutes):
    """
    Generates H5 files for a time-based ablation study.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(original_h5_path).replace('.h5', '')

    # --- 1. Load Original Annotations and Parse Timestamps ---
    with h5py.File(original_h5_path, 'r') as f:
        if 'user_annotation/nuclei_annotations' not in f:
            raise ValueError("Original H5 file does not contain user annotations.")
        annotations_str = f['user_annotation/nuclei_annotations'][()].decode('utf-8')
        original_annotations = json.loads(annotations_str)

    if not original_annotations:
        print("No annotations found. Only creating zero-shot and full (empty) files.")
        
    # Convert string datetimes to datetime objects and find the start time
    all_annotation_items = []
    if original_annotations:
        for key, ann in original_annotations.items():
            # Handle different possible datetime formats
            try:
                ann['datetime_obj'] = datetime.fromisoformat(ann['datetime'])
            except ValueError:
                ann['datetime_obj'] = datetime.strptime(ann['datetime'], '%Y-%m-%d %H:%M:%S.%f')
            all_annotation_items.append(ann)
        
        start_time = min(ann['datetime_obj'] for ann in all_annotation_items)
        print(f"Annotation session start time: {start_time}")
    
    # --- 2. Create Zero-Shot Version ---
    zero_shot_path = os.path.join(output_dir, f"{base_name}.time_0_min.h5")
    shutil.copy(original_h5_path, zero_shot_path)
    print(f"Creating zero-shot file: {zero_shot_path}")
    delete_classification_node(zero_shot_path)
    update_user_annotations(zero_shot_path, {})

    # --- 3. Create Time-Interval Versions ---
    for minutes in time_intervals_minutes:
        if not original_annotations: continue # Skip if no annotations
        
        cutoff_time = start_time + timedelta(minutes=minutes)
        
        # Filter annotations within the time window
        time_sliced_annotations_with_obj = [
            ann for ann in all_annotation_items if ann['datetime_obj'] <= cutoff_time
        ]
        
        # Create a clean copy for serialization and remove the datetime object
        time_sliced_annotations_serializable = [ann.copy() for ann in time_sliced_annotations_with_obj]
        for ann in time_sliced_annotations_serializable:
            del ann['datetime_obj']

        # Re-key the dictionary from 0 to N-1
        time_sliced_dict = {str(i): ann for i, ann in enumerate(time_sliced_annotations_serializable)}
        
        # Create the H5 file for this slice
        time_slice_path = os.path.join(output_dir, f"{base_name}.time_{minutes}_min.h5")
        shutil.copy(original_h5_path, time_slice_path)
        print(f"Creating {minutes}-minute slice file: {time_slice_path} ({len(time_sliced_dict)} annotations)")
        delete_classification_node(time_slice_path)
        update_user_annotations(time_slice_path, time_sliced_dict)

    # --- 4. Create Full Version (a clean copy for reference) ---
    # We need to clean the datetime_obj from the full list as well before saving
    full_annotations_serializable = [ann.copy() for ann in all_annotation_items]
    for ann in full_annotations_serializable:
        if 'datetime_obj' in ann:
            del ann['datetime_obj']
    full_dict = {str(i): ann for i, ann in enumerate(full_annotations_serializable)}

    full_path = os.path.join(output_dir, f"{base_name}.full_duration.h5")
    shutil.copy(original_h5_path, full_path)
    print(f"Creating full-duration file: {full_path}")
    delete_classification_node(full_path)
    # Update the full duration file with a clean version of the annotations
    update_user_annotations(full_path, full_dict)
    
    print("\nTime-based ablation file generation complete.")
    print(f"Total original annotations: {len(original_annotations)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate time-based ablation H5 files from a source annotation file.")
    parser.add_argument("--input_file", required=True, help="Path to the source H5 annotation file (e.g., 'data/preprocessing/annotations/raw/colon.tiff.h5').")
    parser.add_argument("--base_output_dir", default="data/ablations", help="Base directory to save the generated ablation files.")
    
    args = parser.parse_args()

    # Define the time slices you want to test, in minutes
    time_slices = [5, 10, 20, 40] 
    
    # Create a tissue-specific subdirectory for the outputs
    tissue_name = os.path.basename(args.input_file).split('.')[0]
    output_directory_for_tissue = os.path.join(args.base_output_dir, tissue_name)
    
    print(f"--- Processing {tissue_name} ---")
    print(f"Input: {args.input_file}")
    print(f"Outputting to: {output_directory_for_tissue}")
    
    create_time_based_ablation_files(args.input_file, output_directory_for_tissue, time_slices) 