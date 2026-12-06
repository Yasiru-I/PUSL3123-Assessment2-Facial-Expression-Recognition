import argparse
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


class BaselineCNN(nn.Module):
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


class ImprovedCNN(nn.Module):
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 256, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(256 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class DropoutCNN(nn.Module):
    def __init__(self, num_classes: int = 7, dropout_p: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128 * 6 * 6, 128)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def extract_metric(df: pd.DataFrame, candidates: list[str], default=np.nan):
    if df is None or df.empty:
        return default
    row = df.iloc[0]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_map:
            val = row[lower_map[key]]
            try:
                fval = float(val)
                # Normalize 0-1 probabilities to percentages if needed
                if 0.0 <= fval <= 1.0 and ("acc" in key or "prec" in key or "rec" in key or "f1" in key):
                    return round(fval * 100.0, 2)
                return round(fval, 2)
            except (TypeError, ValueError):
                return val
    return default


def load_metrics_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def build_ablation_table(metrics_dir: Path) -> pd.DataFrame:
    experiments = [
        {
            "experiment": "Baseline CNN",
            "arch_expansion": "No",
            "dropout": "No",
            "augmentation": "No",
            "class_weights": "No",
            "csv_path": metrics_dir / "baseline_metrics.csv",
            "checkpoint": "baseline_best.pth",
            "model_type": "baseline",
        },
        {
            "experiment": "Strategy 01: Architecture Improvement",
            "arch_expansion": "Yes (256)",
            "dropout": "No",
            "augmentation": "No",
            "class_weights": "No",
            "csv_path": metrics_dir / "improved_metrics.csv",
            "checkpoint": "improved_best.pth",
            "model_type": "improved",
        },
        {
            "experiment": "Strategy 02: Dropout Regularization",
            "arch_expansion": "No",
            "dropout": "Yes (0.5)",
            "augmentation": "No",
            "class_weights": "No",
            "csv_path": metrics_dir / "dropout_metrics.csv",
            "checkpoint": "dropout_best.pth",
            "model_type": "dropout",
        },
        {
            "experiment": "Strategy 03: Data Augmentation",
            "arch_expansion": "No",
            "dropout": "No",
            "augmentation": "Yes",
            "class_weights": "No",
            "csv_path": metrics_dir / "augmentation_metrics.csv",
            "checkpoint": "augmentation_best.pth",
            "model_type": "baseline",
        },
        {
            "experiment": "Strategy 04: Class Imbalance Handling",
            "arch_expansion": "No",
            "dropout": "No",
            "augmentation": "No",
            "class_weights": "Yes",
            "csv_path": metrics_dir / "class_weighted_metrics.csv",
            "checkpoint": "class_weighted_best.pth",
            "model_type": "baseline",
        },
    ]

    rows = []
    for exp in experiments:
        df = load_metrics_csv(exp["csv_path"])
        val_acc = extract_metric(
            df,
            ["best_validation_accuracy", "validation_accuracy", "val_accuracy", "accuracy"],
        )
        macro_prec = extract_metric(
            df,
            ["macro_precision", "val_macro_precision", "precision"],
        )
        macro_rec = extract_metric(
            df,
            ["macro_recall", "val_macro_recall", "recall"],
        )
        macro_f1 = extract_metric(
            df,
            ["macro_f1", "macro_f1_score", "val_macro_f1", "f1"],
        )
        best_epoch = extract_metric(df, ["best_epoch", "epoch"])
        val_loss = extract_metric(df, ["final_val_loss", "best_val_loss", "val_loss"])

        rows.append({
            "experiment": exp["experiment"],
            "architecture_expansion": exp["arch_expansion"],
            "dropout": exp["dropout"],
            "data_augmentation": exp["augmentation"],
            "class_weights": exp["class_weights"],
            "validation_accuracy_pct": val_acc,
            "macro_precision_pct": macro_prec,
            "macro_recall_pct": macro_rec,
            "macro_f1_pct": macro_f1,
            "best_epoch": best_epoch,
            "final_val_loss": val_loss,
            "checkpoint": exp["checkpoint"],
            "model_type": exp["model_type"],
        })

    return pd.DataFrame(rows)


def plot_ablation_comparison(ablation_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid = ablation_df.dropna(subset=["validation_accuracy_pct"]).copy()
    if valid.empty:
        return

    labels = valid["experiment"].tolist()
    val_acc = valid["validation_accuracy_pct"].astype(float).tolist()
    macro_f1 = valid["macro_f1_pct"].fillna(0.0).astype(float).tolist()

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))
    rects1 = ax.bar(x - width / 2, val_acc, width, label="Validation Accuracy (%)")
    rects2 = ax.bar(x + width / 2, macro_f1, width, label="Macro F1-Score (%)")

    ax.set_ylabel("Score (%)")
    ax.set_title("Ablation Study Comparison Across Strategies (Validation Metrics)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, max(max(val_acc + macro_f1) * 1.18, 70))
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


class TestFolderDataset(Dataset):
    def __init__(self, test_dir: Path, transform) -> None:
        self.samples = []
        for idx, emotion in enumerate(EMOTION_CLASSES):
            for candidate_name in [emotion, emotion.lower(), emotion.upper()]:
                cls_dir = test_dir / candidate_name
                if cls_dir.exists() and cls_dir.is_dir():
                    for img_path in sorted(cls_dir.iterdir()):
                        if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                            self.samples.append((img_path, idx))
                    break
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("L")
            tensor_img = self.transform(img)
        return tensor_img, label


def build_model(model_type: str) -> nn.Module:
    if model_type == "improved":
        return ImprovedCNN(num_classes=len(EMOTION_CLASSES))
    if model_type == "dropout":
        return DropoutCNN(num_classes=len(EMOTION_CLASSES), dropout_p=0.5)
    return BaselineCNN(num_classes=len(EMOTION_CLASSES))


def evaluate_selected_on_test(
    selected_row: pd.Series,
    models_dir: Path,
    data_root: Path,
    metrics_dir: Path,
    graphs_dir: Path,
) -> None:
    ckpt_path = models_dir / str(selected_row["checkpoint"])
    if not ckpt_path.exists():
        print(f"Checkpoint not found at {ckpt_path}; skipping test evaluation.")
        return

    test_dir = data_root / "test"
    if not test_dir.exists():
        print(f"Test directory not found at {test_dir}; skipping test evaluation.")
        return

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    model = build_model(str(selected_row["model_type"])).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    eval_transform = transforms.Compose([
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    test_dataset = TestFolderDataset(test_dir, transform=eval_transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            out = model(x)
            preds.extend(out.argmax(dim=1).cpu().numpy())
            targets.extend(y.numpy())

    targets_np = np.array(targets)
    preds_np = np.array(preds)
    test_acc = (targets_np == preds_np).mean() * 100.0
    test_prec = precision_score(targets_np, preds_np, average="macro", zero_division=0) * 100.0
    test_rec = recall_score(targets_np, preds_np, average="macro", zero_division=0) * 100.0
    test_f1 = f1_score(targets_np, preds_np, average="macro", zero_division=0) * 100.0

    test_summary = pd.DataFrame([{
        "selected_experiment": selected_row["experiment"],
        "checkpoint": selected_row["checkpoint"],
        "test_accuracy_pct": round(test_acc, 2),
        "test_macro_precision_pct": round(test_prec, 2),
        "test_macro_recall_pct": round(test_rec, 2),
        "test_macro_f1_pct": round(test_f1, 2),
    }])
    test_summary.to_csv(metrics_dir / "final_selected_test_metrics.csv", index=False)

    cm = confusion_matrix(targets_np, preds_np)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Final Model ({selected_row['experiment']}) - Test Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(EMOTION_CLASSES))
    plt.xticks(ticks, EMOTION_CLASSES, rotation=45, ha="right")
    plt.yticks(ticks, EMOTION_CLASSES)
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
    plt.savefig(graphs_dir / "final_selected_test_confusion_matrix.png", dpi=150)
    plt.close()

    report = classification_report(
        targets_np, preds_np, target_names=EMOTION_CLASSES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(graphs_dir / "final_selected_test_report.csv")

    print("\n--- Final Selected Model Test Results ---")
    print(test_summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation Study for PUSL3123 Assessment 02")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate best validation model on test set")
    args = parser.parse_args()

    metrics_dir = Path("results/metrics")
    graphs_dir = Path("results/graphs")
    models_dir = Path("models")

    ablation_df = build_ablation_table(metrics_dir)
    ablation_df.to_csv(metrics_dir / "ablation_results.csv", index=False)
    plot_ablation_comparison(ablation_df, graphs_dir / "ablation_comparison.png")

    print("\n--- Ablation Study Results (Validation) ---")
    print(ablation_df.to_string(index=False))

    valid = ablation_df.dropna(subset=["validation_accuracy_pct"]).copy()
    if not valid.empty:
        # Rank by validation accuracy first, then macro F1
        valid["rank_score"] = valid["validation_accuracy_pct"] + 0.001 * valid["macro_f1_pct"].fillna(0.0)
        best_row = valid.sort_values("rank_score", ascending=False).iloc[0]
        print(
            f"\nSelected Best Model (by validation metrics): {best_row['experiment']} "
            f"(Val Acc: {best_row['validation_accuracy_pct']}%, Macro F1: {best_row['macro_f1_pct']}%)"
        )
        if args.eval_test:
            evaluate_selected_on_test(best_row, models_dir, Path(args.data_root), metrics_dir, graphs_dir)


if __name__ == "__main__":
    main()
