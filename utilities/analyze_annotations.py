import argparse
import os
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import json
import matplotlib as mpl

def analyze_annotations(h5_path, output_prefix=""):
    """Analyze annotation data from HDF5 file and generate distribution plots."""
    mpl.rcParams.update({
        'font.size': 18, 'axes.titlesize': 22, 'axes.labelsize': 20,
        'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18
    })

    # --- 1. Define Output Directory ---
    script_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    output_dir = os.path.join(project_root, 'figures', 'annotation_analysis')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # --- 2. Load Data from HDF5 ---
    records = []
    print(f"Reading data from: {h5_path}")
    try:
        with h5py.File(h5_path, 'r') as f:
            h5_key = 'user_annotation/nuclei_annotations'
            if h5_key not in f:
                print(f"Error: Key '{h5_key}' not found in the HDF5 file.")
                return

            print(f"Reading annotations from dataset: '{h5_key}'")
            annotations_dataset = f[h5_key]
            json_string = annotations_dataset[()]
            if isinstance(json_string, bytes):
                json_string = json_string.decode('utf-8')
            annotations_data = json.loads(json_string)

            for item_data in annotations_data.values():
                record = {
                    'cell_class': item_data.get('cell_class'),
                    'datetime': item_data.get('datetime')
                }
                if record['cell_class'] and record['datetime']:
                    records.append(record)

    except Exception as e:
        print(f"An error occurred while reading the HDF5 file: {e}")
        return

    if not records:
        print("No valid annotation records were found. Aborting.")
        return

    print(f"Successfully loaded {len(records)} annotation records.")
    df = pd.DataFrame(records)
    df['datetime'] = pd.to_datetime(df['datetime'])

    # --- 3. Plot Cell Type Distribution ---
    print("Generating cell type distribution plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    cell_type_counts = df['cell_class'].value_counts()
    cell_type_counts.plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    
    ax.set_title('Distribution of Annotated Cell Types', fontweight='bold')
    ax.set_ylabel('Number of Annotations')
    ax.set_xlabel('Cell Class')
    plt.xticks(rotation=45, ha='right')
    ax.grid(True, which='both', linestyle=':', linewidth=0.8)
    plt.tight_layout()
    
    dist_plot_path = os.path.join(output_dir, f'{output_prefix}cell_type_distribution.png')
    plt.savefig(dist_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {dist_plot_path}")
    plt.close(fig)

    # --- 4. Plot Annotation Chronology per Minute ---
    print("Generating annotation chronology plot (per minute)...")
    df['datetime_minute'] = df['datetime'].dt.floor('min')
    minute_counts = df.groupby(['datetime_minute', 'cell_class']).size().unstack(fill_value=0)

    if not minute_counts.empty:
        start_time = minute_counts.index.min()
        elapsed_minutes = ((minute_counts.index - start_time).total_seconds() / 60).astype(int)
        minute_counts.index = elapsed_minutes
    
    fig, ax = plt.subplots(figsize=(14, 8))
    minute_counts.plot(kind='bar', stacked=True, ax=ax, width=0.8)
    
    ax.set_title('Annotation Chronology by Cell Type', fontweight='bold')
    ax.set_ylabel('Number of Annotations')
    ax.set_xlabel('Time (minutes from start)')
    
    if not minute_counts.empty:
        num_values = len(minute_counts.index)
        if num_values > 40:
            tick_frequency = max(1, num_values // 20)
            tick_labels = [str(label) if pos % tick_frequency == 0 else '' 
                           for pos, label in enumerate(minute_counts.index)]
            ax.set_xticks(range(num_values))
            ax.set_xticklabels(tick_labels, rotation=90, ha='center', fontsize=12)
        else:
            plt.xticks(rotation=45, ha='right', fontsize=12)
    
    ax.legend(title='Cell Class', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, which='both', linestyle=':', linewidth=0.8)
    plt.tight_layout(rect=[0, 0, 0.88, 1])

    chrono_plot_path = os.path.join(output_dir, f'{output_prefix}annotation_chronology_stacked_minute.png')
    plt.savefig(chrono_plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to: {chrono_plot_path}")
    plt.close(fig)
    print("\nAnalysis complete.")

def main():
    parser = argparse.ArgumentParser(
        description="Analyze cell annotations from an HDF5 file and generate summary plots.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "h5_path",
        type=str,
        help="Absolute path to the HDF5 file containing nuclei annotations."
    )
    parser.add_argument(
        "--output_prefix",
        type=str,
        default="",
        help="Optional prefix for the output filenames (e.g., 'prostate_sample_')."
    )
    args = parser.parse_args()

    if not os.path.isabs(args.h5_path):
        print("Error: Please provide an absolute path to the HDF5 file.")
        return
        
    if not os.path.exists(args.h5_path):
        print(f"Error: File not found at {args.h5_path}")
        return

    analyze_annotations(args.h5_path, args.output_prefix)

if __name__ == '__main__':
    main()
