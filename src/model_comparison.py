from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parent.parent

METRICS_DIR = ROOT / "results" / "metrics"
GRAPHS_DIR = ROOT / "results" / "graphs"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Model configurations
models = [
    {
        "name": "Baseline CNN",
        "prefix": "baseline",
        "parameters": 683527
    },
    {
        "name": "Improved CNN",
        "prefix": "improved",
        "parameters": 1347207
    },
    {
        "name": "Dropout CNN",
        "prefix": "dropout",
        "parameters": 683527
    }
]

results = []

# Load actual experimental results
for model in models:

    prefix = model["prefix"]

    metrics = pd.read_csv(
        METRICS_DIR / f"{prefix}_metrics.csv"
    )

    history = pd.read_csv(
        METRICS_DIR / f"{prefix}_history.csv"
    )

    # Select validation metrics only
    validation = metrics.loc[
        metrics["dataset"] == "validation"
    ].iloc[0]

    # Find best epoch
    best_epoch = history.loc[
        history["val_accuracy"].idxmax()
    ]

    # Final epoch results
    final_epoch = history.sort_values("epoch").iloc[-1]

    # Calculate training-validation accuracy gap
    accuracy_gap = (
        final_epoch["train_accuracy"]
        - final_epoch["val_accuracy"]
    )

    results.append({
        "Model": model["name"],
        "Accuracy (%)": validation["accuracy"] * 100,
        "Precision (%)": validation["macro_precision"] * 100,
        "Recall (%)": validation["macro_recall"] * 100,
        "F1 Score (%)": validation["macro_f1"] * 100,
        "Parameters": model["parameters"],
        "Best Epoch": int(best_epoch["epoch"]),
        "Final Train Accuracy (%)": final_epoch["train_accuracy"],
        "Final Val Accuracy (%)": final_epoch["val_accuracy"],
        "Final Val Loss": final_epoch["val_loss"],
        "Accuracy Gap (pp)": accuracy_gap
    })

# Create comparison table
comparison_df = pd.DataFrame(results)

# Save comparison CSV
comparison_df.to_csv(
    METRICS_DIR / "member02_model_comparison.csv",
    index=False,
    float_format="%.6f"
)

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 80)

print(comparison_df.round(4).to_string(index=False))

# =========================================
# Graph 01 - Performance comparison
# =========================================

performance_columns = [
    "Accuracy (%)",
    "Precision (%)",
    "Recall (%)",
    "F1 Score (%)"
]

ax = comparison_df.set_index("Model")[
    performance_columns
].T.plot(
    kind="bar",
    figsize=(12, 7),
    color=["#3498db", "#e67e22", "#2ecc71"],
    width=0.8
)

plt.title("CNN Model Performance Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score (%)")
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.legend(title="Model")
plt.grid(axis="y", alpha=0.3)

# Display values above bars
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        fontsize=8,
        padding=3
    )

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "member02_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

# =========================================
# Graph 02 - Training vs validation
# =========================================

ax = comparison_df.set_index("Model")[
    [
        "Final Train Accuracy (%)",
        "Final Val Accuracy (%)"
    ]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#3498db", "#e67e22"]
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.legend([
    "Training Accuracy",
    "Validation Accuracy"
])
plt.grid(axis="y", alpha=0.3)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        fontsize=9,
        padding=3
    )

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "member02_overfitting_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nModel comparison completed successfully!")
print("Comparison CSV saved to:", METRICS_DIR)
print("Comparison graphs saved to:", GRAPHS_DIR)