import os
import pickle
import sys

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


def plot_feature_importance(importances, save_path):
    """Vẽ biểu đồ độ quan trọng của 13 đặc trưng cho mô hình Multi-task Random Forest."""
    fig, ax = plt.subplots(figsize=(8, 5.2))

    order = np.argsort(importances)
    vals = importances[order]
    names = [FEATURE_COLS[i] for i in order]

    bars = ax.barh(names, vals, color="#2563eb")
    ax.set_xlabel("Độ quan trọng")
    ax.set_title("Độ quan trọng đặc trưng - Multi-task Random Forest")
    ax.set_xlim(0, max(vals) * 1.15 if len(vals) > 0 else 1.0)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, vals):
        ax.text(
            val + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.2f}%",
            va="center",
            fontsize=8.5,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_multitask_plots(rf_mt):
    # Vẽ đầy biểu đồ cho mô hình Multi-task Random Forest vào results/random_forest/charts/."""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    split_labels = {"train": "Train", "val": "Validation", "test": "Test"}

    for split in SPLITS:
        X, y_cls, y_reg = load_split(split)
        label = split_labels[split]
        pred_cls, pred_reg = rf_mt.predict(X)

        plot_confusion_matrix(
            y_cls,
            pred_cls,
            label,
            os.path.join(CHARTS_DIR, f"confusion_matrix_{split}.png"),
        )
        plot_regression_scatter(
            y_reg,
            pred_reg,
            label,
            os.path.join(CHARTS_DIR, f"regression_actual_vs_pred_{split}.png"),
        )

    plot_feature_importance(
        rf_mt.feature_importances_,
        os.path.join(CHARTS_DIR, "feature_importance.png"),
    )


def main():
    # Chạy độc lập: nạp mô hình Multi-task đã lưu rồi vẽ toàn bộ biểu đồ vào charts/.
    with open(os.path.join(MODEL_DIR, "rf_multitask.pkl"), "rb") as f:
        rf_mt = pickle.load(f)

    save_multitask_plots(rf_mt)
    print(f"Đã vẽ xong 7 biểu đồ tại {CHARTS_DIR}/")


if __name__ == "__main__":
    main()
