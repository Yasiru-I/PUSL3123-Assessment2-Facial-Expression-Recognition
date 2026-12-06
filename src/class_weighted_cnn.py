import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


EMOTION_CLASSES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BaselineCNN(nn.Module):
    """Exact Baseline CNN architecture (683,527 trainable parameters)."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def resolve_image_path(raw_path: str, data_root: Path, split_col: str, class_idx: int) -> Path:
    p = Path(raw_path)
    candidates = [
        p,
        data_root / p,
        data_root / split_col / p,
        data_root / split_col / EMOTION_CLASSES[class_idx].lower() / p.name,
        data_root / split_col / EMOTION_CLASSES[class_idx] / p.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate image '{raw_path}' under '{data_root}'. "
        "Pass --data-root pointing to your FER2013 directory."
    )


class SplitFERDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: Path, transform=None) -> None:
        self.records = []
        for _, row in df.iterrows():
            class_idx = int(row["class_index"])
            split_val = str(row["split"]).strip().lower()
            resolved = resolve_image_path(str(row["image_path"]), data_root, split_val, class_idx)
            self.records.append((resolved, class_idx))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        img_path, label = self.records[idx]
        with Image.open(img_path) as img:
            img = img.convert("L")
            tensor_img = self.transform(img) if self.transform is not None else transforms.ToTensor()(img)
        return tensor_img, label


def compute_train_class_weights(train_labels: np.ndarray, num_classes: int = 7) -> torch.Tensor:
    """Compute inverse-frequency class weights from the training subset only."""
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    # Balanced inverse-frequency weights scaled so mean weight == 1.0
    weights = total / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += inputs.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / max(total, 1)
    acc = (correct / max(total, 1)) * 100.0
    macro_prec = precision_score(all_targets, all_preds, average="macro", zero_division=0) * 100.0
    macro_rec = recall_score(all_targets, all_preds, average="macro", zero_division=0) * 100.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0) * 100.0

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "targets": np.array(all_targets),
        "preds": np.array(all_preds),
    }


def save_plots_and_report(
    history_df: pd.DataFrame,
    best_epoch: int,
    val_eval: dict,
    graphs_dir: Path,
) -> None:
    graphs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Accuracy Curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_accuracy"], label="Training Accuracy")
    plt.plot(history_df["epoch"], history_df["val_accuracy"], label="Validation Accuracy")
    plt.axvline(best_epoch, color="green", linestyle="--", label=f"Best Epoch: {best_epoch}")
    plt.title("Class-Weighted CNN - Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(graphs_dir / "class_weighted_accuracy_curve.png", dpi=150)
    plt.close()

    # 2. Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Training Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.axvline(best_epoch, color="green", linestyle="--", label=f"Best Epoch: {best_epoch}")
    plt.title("Class-Weighted CNN - Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(graphs_dir / "class_weighted_loss_curve.png", dpi=150)
    plt.close()

    # 3. Validation Confusion Matrix
    cm = confusion_matrix(val_eval["targets"], val_eval["preds"])
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Class-Weighted CNN - Validation Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(EMOTION_CLASSES))
    plt.xticks(tick_marks, EMOTION_CLASSES, rotation=45, ha="right")
    plt.yticks(tick_marks, EMOTION_CLASSES)
    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    plt.ylabel("True Emotion")
    plt.xlabel("Predicted Emotion")
    plt.tight_layout()
    plt.savefig(graphs_dir / "class_weighted_validation_confusion_matrix.png", dpi=150)
    plt.close()

    # 4. Validation Classification Report CSV
    report_dict = classification_report(
        val_eval["targets"],
        val_eval["preds"],
        target_names=EMOTION_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(
        graphs_dir / "class_weighted_validation_report.csv"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strategy 04: Class-Weighted CNN")
    parser.add_argument("--data-root", type=str, default="data", help="Root directory containing FER2013 images")
    parser.add_argument("--split-csv", type=str, default="results/metrics/dataset_split.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    split_df = pd.read_csv(args.split_csv)
    split_df["split_norm"] = split_df["split"].astype(str).str.strip().str.lower()

    train_df = split_df[split_df["split_norm"].isin(["train", "training"])].copy()
    val_df = split_df[split_df["split_norm"].isin(["val", "validation"])].copy()

    class_weights = compute_train_class_weights(
        train_df["class_index"].astype(int).to_numpy(),
        num_classes=len(EMOTION_CLASSES),
    )
    for idx, name in enumerate(EMOTION_CLASSES):
        print(f"Class weight [{idx}: {name:8s}]: {class_weights[idx].item():.4f}")

    base_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    data_root = Path(args.data_root)
    train_dataset = SplitFERDataset(train_df, data_root=data_root, transform=base_transform)
    val_dataset = SplitFERDataset(val_df, data_root=data_root, transform=base_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = BaselineCNN(num_classes=len(EMOTION_CLASSES)).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    models_dir = Path("models")
    metrics_dir = Path("results/metrics")
    graphs_dir = Path("results/graphs")
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    best_epoch = 0
    best_val_eval = None
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += inputs.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = (correct / max(total, 1)) * 100.0

        val_eval = evaluate_model(model, val_loader, criterion, device)

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_eval["loss"],
            "val_accuracy": val_eval["accuracy"],
            "val_macro_precision": val_eval["macro_precision"],
            "val_macro_recall": val_eval["macro_recall"],
            "val_macro_f1": val_eval["macro_f1"],
        })

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_eval['loss']:.4f} | Val Acc: {val_eval['accuracy']:.2f}% | "
            f"Val F1: {val_eval['macro_f1']:.2f}%"
        )

        if val_eval["accuracy"] > best_val_acc:
            best_val_acc = val_eval["accuracy"]
            best_epoch = epoch
            best_val_eval = val_eval
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_accuracy": best_val_acc,
                    "classes": EMOTION_CLASSES,
                    "class_weights": class_weights.cpu(),
                },
                models_dir / "class_weighted_best.pth",
            )

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(metrics_dir / "class_weighted_history.csv", index=False)

    final_row = history_rows[-1]
    metrics_summary = pd.DataFrame([{
        "strategy": "Strategy_04_Class_Imbalance",
        "best_validation_accuracy": best_val_eval["accuracy"],
        "macro_precision": best_val_eval["macro_precision"],
        "macro_recall": best_val_eval["macro_recall"],
        "macro_f1": best_val_eval["macro_f1"],
        "best_epoch": best_epoch,
        "trainable_parameters": trainable_params,
        "final_train_accuracy": final_row["train_accuracy"],
        "final_val_accuracy": final_row["val_accuracy"],
        "final_val_loss": final_row["val_loss"],
    }])
    metrics_summary.to_csv(metrics_dir / "class_weighted_metrics.csv", index=False)

    save_plots_and_report(history_df, best_epoch, best_val_eval, graphs_dir)
    print(f"Done. Best Val Acc: {best_val_acc:.2f}% at epoch {best_epoch}.")


if __name__ == "__main__":
    main()
