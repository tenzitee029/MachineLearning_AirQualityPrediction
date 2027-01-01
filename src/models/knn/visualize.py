"""
Module vẽ biểu đồ đánh giá cho Multi-task KNN và lưu vào results/knn/charts/:
  - confusion_matrix_train.png / _val.png / _test.png
  - regression_actual_vs_pred_train.png / _val.png / _test.png
  - feature_weights.png
  - tuning_k.png

Có thể được gọi từ notebook hoặc chạy độc lập sau khi đã train xong:
    python -m src.models.knn.visualize
"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.knn.metrics import (
    CLASS_NAMES,
    FEATURE_COLS,
    MODEL_DIR,
    RESULT_DIR,
    build_confusion_matrix,
    load_split,
)


CHARTS_DIR = RESULT_DIR / "charts"

SPLITS = ("train", "val", "test")


def plot_confusion_matrix(y_true, y_pred, split_label, save_path):
    """Vẽ ma trận nhầm lẫn của bài toán phân loại."""

    cm = build_confusion_matrix(y_true, y_pred, len(CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))

    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")

    ax.set_title(f"Ma trận nhầm lẫn - Multi-task KNN ({split_label})")

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            color = "white" if cm[i, j] > cm.max() * 0.5 else "black"

            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color=color,
                fontweight="bold"
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_regression_scatter(y_true, y_pred, split_label, save_path):
    """So sánh AQI thực tế và AQI dự đoán."""

    fig, ax = plt.subplots(figsize=(7, 5.5))

    ax.scatter(
        y_true, y_pred,
        alpha=0.35,
        s=14,
        color="#2563eb"
    )

    max_val = max(np.max(y_true), np.max(y_pred))

    ax.plot(
        [0, max_val],
        [0, max_val],
        "r--",
        linewidth=1.6,
        label="Đường lý tưởng (y = x)"
    )

    ax.set_xlabel("AQI thực tế")
    ax.set_ylabel("AQI dự đoán")

    ax.set_title(
        f"So sánh AQI thực tế và dự đoán - Multi-task KNN ({split_label})"
    )

    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_feature_weights(weights, save_path):
    """Vẽ trọng số đặc trưng đã tối ưu cho cả hai nhiệm vụ."""

    weights = np.asarray(weights)

    order = np.argsort(weights)

    fig, ax = plt.subplots(figsize=(8, 5.2))

    ax.barh(
        [FEATURE_COLS[i] for i in order],
        weights[order],
        color="#16a34a"
    )

    ax.axvline(
        1.0,
        color="gray",
        linestyle="--",
        label="Trọng số ban đầu"
    )

    ax.set_title("Trọng số đặc trưng - Multi-task KNN")
    ax.set_xlabel("Feature Weight")
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_tuning(best_k, save_path):
    """So sánh kết quả dò K trước và sau tối ưu trọng số."""

    df = pd.read_csv(RESULT_DIR / "tuning.csv")

    initial = df[df["stage"] == "initial_k"].sort_values("k")
    final = df[df["stage"] == "final_k"].sort_values("k")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metrics = [
        ("Macro-F1", "Validation Macro-F1"),
        ("RMSE", "Validation RMSE"),
        ("joint_score", "Validation Joint Score")
    ]

    for ax, (metric, title) in zip(axes, metrics):

        ax.plot(
            initial["k"],
            initial[metric],
            marker="o",
            color="#64748b",
            label="Trước tối ưu trọng số"
        )

        ax.plot(
            final["k"],
            final[metric],
            marker="o",
            color="#2563eb",
            label="Sau tối ưu trọng số"
        )

        ax.axvline(
            best_k,
            color="red",
            linestyle="--",
            label=f"Best K = {best_k}"
        )

        ax.set_title(title)
        ax.set_xlabel("Số láng giềng K")
        ax.set_ylabel(title)

        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def save_multitask_plots(knn_mt, splits_data=None):
    """Vẽ và lưu toàn bộ biểu đồ đánh giá Multi-task KNN."""

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    split_labels = {
        "train": "Train",
        "val": "Validation",
        "test": "Test"
    }

    for split in SPLITS:

        if splits_data is None:
            X, y_cls, y_reg = load_split(split)
            pred_cls, pred_reg = knn_mt.predict(X)
        else:
            y_cls, pred_cls, y_reg, pred_reg = splits_data[split]

        label = split_labels[split]

        plot_confusion_matrix(
            y_cls,
            pred_cls,
            label,
            CHARTS_DIR / f"confusion_matrix_{split}.png"
        )

        plot_regression_scatter(
            y_reg,
            pred_reg,
            label,
            CHARTS_DIR / f"regression_actual_vs_pred_{split}.png"
        )

    plot_feature_weights(
        knn_mt.feature_weights,
        CHARTS_DIR / "feature_weights.png"
    )

    plot_tuning(
        knn_mt.k,
        CHARTS_DIR / "tuning_k.png"
    )


def main():
    """Nạp mô hình Multi-task đã lưu và vẽ biểu đồ."""

    with open(MODEL_DIR / "knn_multitask.pkl", "rb") as f:
        knn_mt = pickle.load(f)

    save_multitask_plots(knn_mt)

    print(f"Đã vẽ xong 8 biểu đồ tại {CHARTS_DIR}/")


if __name__ == "__main__":
    main()