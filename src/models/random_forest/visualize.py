"""
Module vẽ biểu đồ đánh giá cho Random Forest và lưu vào results/random_forest/charts/:
  - confusion_matrix_train.png / _val.png / _test.png
  - regression_actual_vs_pred_train.png / _val.png / _test.png
  - feature_importance.png

Có thể được gọi từ train.py hoặc chạy độc lập sau khi đã train xong:
    python src/models/random_forest/visualize.py
"""

import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.random_forest.metrics import (
    CLASS_NAMES,
    FEATURE_COLS,
    MODEL_DIR,
    RESULT_DIR,
    build_confusion_matrix,
    load_split,
)

CHARTS_DIR = os.path.join(RESULT_DIR, "charts")
SPLITS = ("train", "val", "test")


def plot_confusion_matrix(y_true, y_pred, split_label, save_path):
    cm = build_confusion_matrix(y_true, y_pred, len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(f"Ma trận nhầm lẫn - Random Forest Phân loại ({split_label})")
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_regression_scatter(y_true, y_pred, split_label, save_path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(y_true, y_pred, alpha=0.35, s=14, color="#2563eb")
    max_val = max(np.max(y_true), np.max(y_pred))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.6, label="Đường lý tưởng (y = x)")
    ax.set_xlabel("AQI thực tế")
    ax.set_ylabel("AQI dự đoán")
    ax.set_title(f"So sánh AQI thực tế và dự đoán - Random Forest Hồi quy ({split_label})")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_feature_importance(imp_cls, imp_reg, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    order_c = np.argsort(imp_cls)
    axes[0].barh([FEATURE_COLS[i] for i in order_c], imp_cls[order_c], color="#2563eb")
    axes[0].set_title("Độ quan trọng đặc trưng - Phân loại")
    axes[0].grid(axis="x", linestyle=":", alpha=0.6)

    order_r = np.argsort(imp_reg)
    axes[1].barh([FEATURE_COLS[i] for i in order_r], imp_reg[order_r], color="#ea580c")
    axes[1].set_title("Độ quan trọng đặc trưng - Hồi quy")
    axes[1].grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_plots(rf_cls, rf_reg):
    """Vẽ đầy đủ biểu đồ cho cả 3 tập train, val, test vào results/random_forest/charts/."""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    split_labels = {"train": "Train", "val": "Validation", "test": "Test"}

    for split in SPLITS:
        X, y_cls, y_reg = load_split(split)
        label = split_labels[split]

        plot_confusion_matrix(
            y_cls,
            rf_cls.predict(X),
            label,
            os.path.join(CHARTS_DIR, f"confusion_matrix_{split}.png"),
        )
        plot_regression_scatter(
            y_reg,
            rf_reg.predict(X),
            label,
            os.path.join(CHARTS_DIR, f"regression_actual_vs_pred_{split}.png"),
        )

    plot_feature_importance(
        rf_cls.feature_importances_,
        rf_reg.feature_importances_,
        os.path.join(CHARTS_DIR, "feature_importance.png"),
    )


def main():
    """Chạy độc lập: nạp 2 mô hình đã lưu rồi vẽ toàn bộ biểu đồ vào charts/."""
    with open(os.path.join(MODEL_DIR, "rf_classifier.pkl"), "rb") as f:
        rf_cls = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "rf_regressor.pkl"), "rb") as f:
        rf_reg = pickle.load(f)

    save_plots(rf_cls, rf_reg)
    print(f"Đã vẽ xong 7 biểu đồ tại {CHARTS_DIR}/")


if __name__ == "__main__":
    main()
