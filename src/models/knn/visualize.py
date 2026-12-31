"""
Module vẽ biểu đồ đánh giá cho KNN và lưu vào results/knn/charts/:
  - confusion_matrix_train.png / _val.png / _test.png
  - regression_actual_vs_pred_train.png / _val.png / _test.png
  - tuning_k.png

Cách chạy từ thư mục gốc dự án:
    python -m src.models.knn.visualize
"""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.knn.metrics import (
    CLASS_NAMES,
    LABEL_TO_ID,
    RESULT_DIR,
    build_confusion_matrix
)


CHARTS_DIR = RESULT_DIR / "charts"

SPLITS = ("train", "val", "test")


def plot_confusion_matrix(y_true, y_pred, split_label, save_path):
    """Vẽ ma trận nhầm lẫn của bài toán phân loại."""

    cm = build_confusion_matrix(
        y_true,
        y_pred,
        len(CLASS_NAMES)
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=30,
        ha="right"
    )

    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")

    ax.set_title(
        f"Ma trận nhầm lẫn - KNN Phân loại ({split_label})"
    )

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):

            color = (
                "white"
                if cm[i, j] > cm.max() * 0.5
                else "black"
            )

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=color,
                fontweight="bold"
            )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_regression_scatter(y_true, y_pred, split_label, save_path):
    """So sánh AQI thực tế và AQI dự đoán."""

    fig, ax = plt.subplots(figsize=(7, 5.5))

    ax.scatter(
        y_true,
        y_pred,
        alpha=0.35,
        s=14,
        color="#2563eb"
    )

    max_val = max(
        np.max(y_true),
        np.max(y_pred)
    )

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
        f"So sánh AQI thực tế và dự đoán - KNN Hồi quy ({split_label})"
    )

    ax.grid(True, linestyle=":", alpha=0.6)

    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_tuning(save_path):
    """Vẽ kết quả dò tham số K trên tập Validation."""

    df = pd.read_csv(RESULT_DIR / "tuning.csv")

    cls = df[
        df["task"] == "classification"
    ].sort_values("value")

    reg = df[
        df["task"] == "regression"
    ].sort_values("value")

    with open(
        RESULT_DIR / "best_params.json",
        "r",
        encoding="utf-8"
    ) as file:
        best_params = json.load(file)

    best_k_cls = best_params["classification"]["k"]

    best_k_reg = best_params["regression"]["k"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5.2)
    )

    # Biểu đồ Classification
    axes[0].plot(
        cls["value"],
        cls["Macro-F1"],
        marker="o",
        color="#2563eb"
    )

    axes[0].axvline(
        best_k_cls,
        color="red",
        linestyle="--",
        label=f"Best K = {best_k_cls}"
    )

    axes[0].set_title("Dò K - Classification")
    axes[0].set_xlabel("Số láng giềng K")
    axes[0].set_ylabel("Validation Macro F1")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # Biểu đồ Regression
    axes[1].plot(
        reg["value"],
        reg["RMSE"],
        marker="o",
        color="#ea580c"
    )

    axes[1].axvline(
        best_k_reg,
        color="red",
        linestyle="--",
        label=f"Best K = {best_k_reg}"
    )

    axes[1].set_title("Dò K - Regression")
    axes[1].set_xlabel("Số láng giềng K")
    axes[1].set_ylabel("Validation RMSE")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_plots():
    """Vẽ đầy đủ biểu đồ cho cả ba tập Train, Validation và Test."""

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    split_labels = {
        "train": "Train",
        "val": "Validation",
        "test": "Test"
    }

    for split in SPLITS:

        # Đọc kết quả dự đoán đã lưu từ train.py
        df = pd.read_csv(
            RESULT_DIR / f"predictions_{split}.csv"
        )

        y_true_cls = df["category_actual"].map(
            LABEL_TO_ID
        ).to_numpy(dtype=np.int64)

        y_pred_cls = df["category_predicted"].map(
            LABEL_TO_ID
        ).to_numpy(dtype=np.int64)

        y_true_reg = df["aqi_actual"].to_numpy(
            dtype=np.float64
        )

        y_pred_reg = df["aqi_predicted"].to_numpy(
            dtype=np.float64
        )

        label = split_labels[split]

        plot_confusion_matrix(
            y_true_cls,
            y_pred_cls,
            label,
            CHARTS_DIR / f"confusion_matrix_{split}.png"
        )

        plot_regression_scatter(
            y_true_reg,
            y_pred_reg,
            label,
            CHARTS_DIR / f"regression_actual_vs_pred_{split}.png"
        )

    plot_tuning(
        CHARTS_DIR / "tuning_k.png"
    )


def main():
    save_plots()

    print(
        f"Đã vẽ xong 7 biểu đồ tại {CHARTS_DIR}/"
    )


if __name__ == "__main__":
    main()