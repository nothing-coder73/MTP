import matplotlib.pyplot as plt
import numpy as np

def read_labels(file_path):
    """Read frame-wise labels from a txt file into a list."""
    with open(file_path, "r") as f:
        labels = f.read().strip().split()
    return labels

def plot_segmentation(gt_file, mstcn_file, mstcnpp_file, proposed_file, save_path="segmentation_viz.png"):
    # Read labels
    gt_labels = read_labels(gt_file)
    mstcn_labels = read_labels(mstcn_file)
    mstcnpp_labels = read_labels(mstcnpp_file)
    proposed_labels = read_labels(proposed_file)

    # Collect all unique labels across all files
    unique_labels = list(set(gt_labels + mstcn_labels + mstcnpp_labels + proposed_labels))
    unique_labels.sort()

    # Assign colors for each label
    cmap = plt.get_cmap("tab20b", len(unique_labels))
    label_to_color = {label: cmap(i) for i, label in enumerate(unique_labels)}

    # Convert label sequences to color arrays
    def labels_to_colors(labels):
        return [label_to_color[label] for label in labels]

    data = [
        ("GT", labels_to_colors(gt_labels)),
        ("MS-TCN", labels_to_colors(mstcn_labels)),
        ("MS-TCN++", labels_to_colors(mstcnpp_labels)),
        ("Proposed", labels_to_colors(proposed_labels))
    ]

    # Plot
    plt.figure(figsize=(12, 4))
    for i, (name, colors) in enumerate(data):
        plt.subplot(len(data), 1, i + 1)
        plt.imshow([colors], aspect="auto")
        plt.ylabel(name, rotation=0, labelpad=40, va="center", fontsize=10)
        plt.xticks([])
        plt.yticks([])

    # Add legend
    patches = [plt.matplotlib.patches.Patch(color=label_to_color[label], label=label) for label in unique_labels]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

# Example usage:
plot_segmentation("Final_MSTCN_repo/data/Training_dataset_5_task/ground_truth/2489.txt", "Final_MSTCN_repo/data/Training_dataset_5_task/ground_truth/2486.txt", "Final_MSTCN_repo/data/Training_dataset_5_task/ground_truth/2490.txt", "Final_MSTCN_repo/results/Training_dataset_5_task/split_test/2489")
