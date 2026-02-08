import os
import shutil
from sklearn.model_selection import train_test_split

# Define the source and destination directories
source_images_dir = r"E:\LittlePaperProject\Fishes\obbpose_filtered\zhuanli\datasetResource\images"
source_labels_dir = r"E:\LittlePaperProject\Fishes\obbpose_filtered\zhuanli\datasetResource\labels"
base_output_dir = r"E:\LittlePaperProject\Fishes\obbpose_filtered\zhuanli\trainDataset"

# Define the output directories structure
output_images_dir = os.path.join(base_output_dir, "images")
output_labels_dir = os.path.join(base_output_dir, "labels")

# Create train/val/test subdirectories
train_images_dir = os.path.join(output_images_dir, "train")
val_images_dir = os.path.join(output_images_dir, "val")
test_images_dir = os.path.join(output_images_dir, "test")
train_labels_dir = os.path.join(output_labels_dir, "train")
val_labels_dir = os.path.join(output_labels_dir, "val")
test_labels_dir = os.path.join(output_labels_dir, "test")

# Create all directories if they don't exist
for dir_path in [train_images_dir, val_images_dir, test_images_dir,
                 train_labels_dir, val_labels_dir, test_labels_dir]:
    os.makedirs(dir_path, exist_ok=True)


def collect_file_pairs(images_dir, labels_dir):
    """
    Collect all image and corresponding label file pairs.

    Args:
        images_dir (str): Directory containing images
        labels_dir (str): Directory containing labels

    Returns:
        list: List of tuples (image_path, label_path)
    """
    file_pairs = []

    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        print(f"Error: Source directories not found!")
        print(f"Images dir: {images_dir}")
        print(f"Labels dir: {labels_dir}")
        return file_pairs

    # Get all image files
    image_files = [f for f in os.listdir(images_dir)
                   if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    print(f"Found {len(image_files)} image files")

    # Create pairs of image and label files
    for image_file in image_files:
        label_file = os.path.splitext(image_file)[0] + ".txt"
        image_path = os.path.join(images_dir, image_file)
        label_path = os.path.join(labels_dir, label_file)

        # Check if corresponding label file exists
        if os.path.exists(label_path):
            file_pairs.append((image_path, label_path))
        else:
            print(f"Warning: Label file not found for {image_file}")

    return file_pairs


def split_data_three_way(file_pairs, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """
    Split data into train, validation, and test sets.

    Args:
        file_pairs (list): List of (image_path, label_path) tuples
        train_ratio (float): Ratio for training data (default: 0.7)
        val_ratio (float): Ratio for validation data (default: 0.2)
        test_ratio (float): Ratio for test data (default: 0.1)

    Returns:
        tuple: (train_pairs, val_pairs, test_pairs)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, \
        "Ratios must sum to 1.0"

    # First split: separate train+val from test
    train_val_pairs, test_pairs = train_test_split(
        file_pairs,
        test_size=test_ratio,
        random_state=42
    )

    # Second split: separate train from val
    # Calculate the proportion of val in the remaining data
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_pairs, val_pairs = train_test_split(
        train_val_pairs,
        test_size=val_ratio_adjusted,
        random_state=42
    )

    return train_pairs, val_pairs, test_pairs


def copy_files(file_pairs, images_dest, labels_dest, split_name):
    """
    Copy files to destination directories.
    NOTE: This COPIES files, it does NOT move or delete the originals!

    Args:
        file_pairs (list): List of (image_path, label_path) tuples
        images_dest (str): Destination directory for images
        labels_dest (str): Destination directory for labels
        split_name (str): Name of the split (train/val/test)
    """
    print(f"\nCopying {split_name} files...")
    print(f"Number of {split_name} samples: {len(file_pairs)}")

    for i, (image_path, label_path) in enumerate(file_pairs):
        image_filename = os.path.basename(image_path)
        label_filename = os.path.basename(label_path)

        # COPY files (using copy2 to preserve metadata)
        # This creates a copy - original files remain untouched!
        shutil.copy2(image_path, os.path.join(images_dest, image_filename))
        shutil.copy2(label_path, os.path.join(labels_dest, label_filename))

        if (i + 1) % 100 == 0:
            print(f"  Copied {i + 1}/{len(file_pairs)} {split_name} files...")

    print(f"✓ Completed copying {len(file_pairs)} {split_name} files")
    print(f"  (Original files in AresourceDataset remain untouched)")


def create_yaml_config(base_output_dir, nc=1, names=['fish']):
    """
    Create a YAML configuration file for YOLO training.

    Args:
        base_output_dir (str): Base output directory
        nc (int): Number of classes
        names (list): List of class names
    """
    yaml_content = f"""# YOLOv11 OBB+Pose Dataset Configuration

# Dataset paths (relative to YOLO's working directory)
path: {base_output_dir}
train: images/train
val: images/val
test: images/test  # Optional

# Classes
nc: {nc}  # number of classes
names: {names}  # class names

# Keypoints configuration for pose estimation
kpt_shape: [6, 3]  # 6 keypoints, 3 values each (x, y, visibility)
kpt_names: ['mouth', 'head', 'body1', 'body2', 'fin', 'tail']

# Flip indices for augmentation (horizontal flip)
flip_idx: [5, 4, 3, 2, 1, 0]  # tail, fin, body2, body1, head, mouth

# Dataset statistics
# Train: 70% of data
# Val: 20% of data
# Test: 10% of data
"""

    yaml_path = os.path.join(base_output_dir, "dataset.yaml")
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✓ Created dataset configuration: {yaml_path}")


def print_dataset_statistics(train_pairs, val_pairs, test_pairs):
    """Print statistics about the dataset split."""
    total = len(train_pairs) + len(val_pairs) + len(test_pairs)

    print("\n" + "=" * 50)
    print("DATASET SPLIT STATISTICS")
    print("=" * 50)
    print(f"Total samples: {total}")
    print(f"Training set: {len(train_pairs)} samples ({len(train_pairs) / total * 100:.1f}%)")
    print(f"Validation set: {len(val_pairs)} samples ({len(val_pairs) / total * 100:.1f}%)")
    print(f"Test set: {len(test_pairs)} samples ({len(test_pairs) / total * 100:.1f}%)")
    print("=" * 50)


if __name__ == '__main__':
    print("Starting dataset organization...")
    print("NOTE: This script COPIES files - originals will remain in AresourceDataset")
    print(f"\nSource images: {source_images_dir}")
    print(f"Source labels: {source_labels_dir}")
    print(f"Output directory: {base_output_dir}")

    # Collect all file pairs
    file_pairs = collect_file_pairs(source_images_dir, source_labels_dir)

    if not file_pairs:
        print("No valid file pairs found. Exiting...")
        exit(1)

    print(f"\nFound {len(file_pairs)} valid image-label pairs")

    # Split the data into train, val, and test sets
    train_pairs, val_pairs, test_pairs = split_data_three_way(
        file_pairs,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1
    )

    # Print statistics
    print_dataset_statistics(train_pairs, val_pairs, test_pairs)

    # Copy files to their respective directories
    copy_files(train_pairs, train_images_dir, train_labels_dir, "train")
    copy_files(val_pairs, val_images_dir, val_labels_dir, "val")
    copy_files(test_pairs, test_images_dir, test_labels_dir, "test")

    # Create YAML configuration file
    create_yaml_config(base_output_dir)

    print("\n✅ Dataset organization completed successfully!")
    print("✅ Original files in AresourceDataset remain untouched!")
    print(f"\nDataset structure created at: {base_output_dir}")
    print("├── dataset.yaml")
    print("├── images/")
    print("│   ├── train/")
    print("│   ├── val/")
    print("│   └── test/")
    print("└── labels/")
    print("    ├── train/")
    print("    ├── val/")
    print("    └── test/")