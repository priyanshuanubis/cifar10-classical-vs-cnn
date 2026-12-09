"""High-value diagnostic and comparison figures saved to reports/figures/."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CIFAR10_CLASSES, FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def plot_pca_variance(pca, filename: str = "01_pca_variance.png"):
    """Plot cumulative explained variance vs. number of PCA components."""
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_comp = len(cum_var)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, n_comp + 1), cum_var * 100, linewidth=2, color="#2563eb")
    ax.axhline(95, color="#dc2626", linestyle="--", label=f"95% Variance ({n_comp} components)")
    ax.set_title("PCA Cumulative Explained Variance on CIFAR-10 Raw Pixels")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_feature_ablation(df: pd.DataFrame, filename: str = "02_feature_ablation.png"):
    """Grouped bar chart of traditional model accuracy across feature representations."""
    trad = df[df["model"] != "CifarResNet_CNN"]
    if trad.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=trad, x="model", y="accuracy", hue="features", ax=ax, palette="viridis")
    ax.set_title("Feature Engineering Ablation: Traditional ML Test Accuracy")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Feature Set")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, filename: str = "03_model_comparison_metrics.png"):
    """Compare the best configuration of each model across Accuracy, Macro-F1, and Weighted-F1."""
    best_df = df.sort_values("accuracy", ascending=False).groupby("model", as_index=False).first()
    melted = best_df.melt(
        id_vars=["model", "features"],
        value_vars=["accuracy", "macro_f1", "weighted_f1"],
        var_name="metric",
        value_name="score",
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="model", y="score", hue="metric", ax=ax, palette="Set2")
    ax.set_title("Best Configuration per Model: Overall & Macro/Weighted Metrics")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_compute_vs_accuracy(df: pd.DataFrame, filename: str = "04_compute_vs_accuracy.png"):
    """Scatter plot of training time vs. test accuracy across all evaluated runs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="train_time_s",
        y="accuracy",
        hue="model",
        style="features",
        s=120,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_title("Accuracy vs. Training Time Tradeoff (Log Scale)")
    ax.set_xlabel("Training Time (seconds, log scale)")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_cnn_training_curves(history: dict, filename: str = "05_cnn_training_curves.png"):
    """Two-panel training and validation loss/accuracy curves for the CNN."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("CNN Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("CNN Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_confusion_matrices(
    cm_trad: np.ndarray,
    trad_title: str,
    cm_cnn: np.ndarray | None = None,
    filename: str = "06_confusion_matrices.png",
):
    """Side-by-side row-normalized confusion matrices for best traditional model vs. CNN."""
    ncols = 2 if cm_cnn is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 6.5))
    if ncols == 1:
        axes = [axes]

    panels = [(cm_trad, f"Best Traditional: {trad_title}")]
    if cm_cnn is not None:
        panels.append((cm_cnn, "CifarResNet CNN"))

    for ax, (cm, title) in zip(axes, panels):
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CIFAR10_CLASSES,
            yticklabels=CIFAR10_CLASSES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)
