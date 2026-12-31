"""
Module chứa cấu hình chung, hàm đọc dữ liệu đã chuẩn hóa
và các hàm đánh giá KNN bằng NumPy.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Thư mục gốc của dự án
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data/processed"
MODEL_DIR = PROJECT_ROOT / "saved_models/knn"
RESULT_DIR = PROJECT_ROOT / "results/knn"


# 13 đặc trưng đầu vào
FEATURE_COLS = [
    "co", "no", "no2", "o3", "so2",
    "pm2_5", "pm10", "nh3",
    "temperature_C", "humidity_%",
    "rain_mm", "wind_speed_kmh",
    "is_event_anomaly"
]

CLASS_NAMES = [
    "Tốt",
    "Trung bình",
    "Kém",
    "Xấu",
    "Rất xấu",
    "Nguy hại"
]

LABEL_TO_ID = {
    name: i for i, name in enumerate(CLASS_NAMES)
}


def load_split(split_name):
    """Đọc tập dữ liệu Train, Validation hoặc Test đã chuẩn hóa."""
    path = DATA_DIR / f"{split_name}.csv"

    df = pd.read_csv(path)

    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    y_cls = np.array(
        [LABEL_TO_ID[c] for c in df["category"]],
        dtype=np.int64
    )

    y_reg = df["aqi"].to_numpy(dtype=np.float64)

    return X, y_cls, y_reg


# ==============================================================================
# CÁC HÀM ĐÁNH GIÁ PHÂN LOẠI (CLASSIFICATION)
# ==============================================================================

def build_confusion_matrix(y_true, y_pred, num_classes=None):
    """Tạo ma trận nhầm lẫn: hàng là nhãn thực tế, cột là nhãn dự đoán."""
    if num_classes is None:
        num_classes = len(CLASS_NAMES)

    cm = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    for actual, pred in zip(y_true, y_pred):
        cm[int(actual), int(pred)] += 1

    return cm


def eval_cls(y_true, y_pred):
    """Tính Accuracy, Macro Precision, Macro Recall và Macro F1."""
    num_classes = len(CLASS_NAMES)

    cm = build_confusion_matrix(
        y_true,
        y_pred,
        num_classes
    )

    accuracy = float(np.mean(y_true == y_pred))

    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp

        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0

        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "Accuracy": accuracy,
        "Macro-P": float(np.mean(precisions)),
        "Macro-R": float(np.mean(recalls)),
        "Macro-F1": float(np.mean(f1s))
    }


# ==============================================================================
# CÁC HÀM ĐÁNH GIÁ HỒI QUY (REGRESSION)
# ==============================================================================

def eval_reg(y_true, y_pred):
    """Tính MAE, MSE, RMSE và R2."""
    errors = y_true - y_pred

    mae = float(np.mean(np.abs(errors)))

    mse = float(np.mean(errors ** 2))

    rmse = float(np.sqrt(mse))

    ss_res = float(np.sum(errors ** 2))

    ss_tot = float(
        np.sum((y_true - np.mean(y_true)) ** 2)
    )

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }