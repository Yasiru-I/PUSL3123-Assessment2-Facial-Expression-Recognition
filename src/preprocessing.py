
from pathlib import Path
import csv

from torchvision import datasets, transforms
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split

# Dataset paths
ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "train"
TEST_DIR = ROOT / "data" / "test"

# Configuration
IMAGE_SIZE = 48
RANDOM_SEED = 42
VALIDATION_SIZE = 0.20

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


def prepare_datasets():

    # Load original datasets
    full_train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=transform
    )

    # Create reproducible stratified split
    indices = list(range(len(full_train_dataset)))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=full_train_dataset.targets
    )

    # Create training and validation subsets
    train_dataset = Subset(
        full_train_dataset,
        train_indices
    )

    val_dataset = Subset(
        full_train_dataset,
        val_indices
    )

    return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":

    train_dataset, val_dataset, test_dataset = (
        prepare_datasets()
    )

    # Display dataset information
    print("Dataset Split Summary")
    print("-" * 35)

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))

    print("Classes:", test_dataset.classes)

    # Check preprocessed image
    image, label = train_dataset[0]

    print("\nPreprocessed Image Information")
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum value:", image.min().item())
    print("Maximum value:", image.max().item())
    print("Class label:", label)

    # Save split information
    save_dir = ROOT / "results" / "metrics"
    save_dir.mkdir(parents=True, exist_ok=True)

    split_path = save_dir / "dataset_split.csv"

    with open(split_path, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["image_path", "class_index", "split"])

        for split_name, subset in [
            ("train", train_dataset),
            ("validation", val_dataset)
        ]:
            for index in subset.indices:

                path, target = subset.dataset.samples[index]

                relative_path = Path(path).relative_to(
                    ROOT / "data"
                ).as_posix()

                writer.writerow([
                    relative_path,
                    target,
                    split_name
                ])

    print("\nDataset split saved to:", split_path)

