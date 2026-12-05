
from pathlib import Path
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np

# Dataset paths
ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "train"
TEST_DIR = ROOT / "data" / "test"

# Load datasets
train_dataset = datasets.ImageFolder(TRAIN_DIR)
test_dataset = datasets.ImageFolder(TEST_DIR)

# Dataset information
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)

# Class distribution
classes = train_dataset.classes

train_counts = [
    train_dataset.targets.count(i)
    for i in range(len(classes))
]

test_counts = [
    test_dataset.targets.count(test_dataset.class_to_idx[name])
    for name in classes
]

print("\nClass Distribution:")

for name, train_count, test_count in zip(
    classes, train_counts, test_counts
):
    print(f"{name}: Train={train_count}, Test={test_count}")

# Plot class distribution
x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    train_counts,
    width,
    label="Training",
    color="steelblue"
)

plt.bar(
    x + width / 2,
    test_counts,
    width,
    label="Testing",
    color="orange"
)

plt.xlabel("Facial Expression Classes")
plt.ylabel("Number of Images")
plt.title("FER2013 Class Distribution")
plt.xticks(x, classes)
plt.legend()
plt.tight_layout()

# Create results directory
save_dir = ROOT / "results" / "graphs"
save_dir.mkdir(parents=True, exist_ok=True)

# Save graph
graph_path = save_dir / "class_distribution.png"

plt.savefig(graph_path, dpi=300)

print("\nGraph saved to:", graph_path)

plt.show()
