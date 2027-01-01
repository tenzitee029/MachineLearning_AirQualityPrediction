"""
Module chứa cấu hình chung (13 đặc trưng, 6 nhãn VN-AQI), hàm đọc dữ liệu
và các hàm tính metrics bằng NumPy thuần (không dùng scikit-learn),
đồng bộ với src/models/random_forest/metrics.py.
"""

import os
import numpy as np
import pandas as pd

# Thư mục gốc của dự án (đi lên 3 cấp từ src/models/decision_tree/metrics.py)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "unscaled")
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models", "decision_tree")
RESULT_DIR = os.path.join(PROJECT_ROOT, "results", "decision_tree")

# 13 đặc trưng đầu vào (đồng bộ với random_forest/metrics.py)
FEATURE_COLS = [
    "co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3",
    "temperature_C", "humidity_%", "rain_mm", "wind_speed_kmh",
    "is_event_anomaly",
]

CLASS_NAMES = ["Tốt", "Trung bình", "Kém", "Xấu", "Rất xấu", "Nguy hại"]
LABEL_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_split(split_name):
    """Đọc 1 tập dữ liệu ('train', 'val' hoặc 'test') từ data/unscaled/."""
    path = os.path.join(DATA_DIR, f"{split_name}.csv")
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_cls = np.array([LABEL_TO_ID[c] for c in df["category"]], dtype=np.int64)
    y_reg = df["aqi"].to_numpy(dtype=np.float64)
    return X, y_cls, y_reg


# ==============================================================================
# CÁC HÀM ĐÁNH GIÁ PHÂN LOẠI (CLASSIFICATION)
# ==============================================================================
def build_confusion_matrix(y_true, y_pred, num_classes=None):
    """Tạo ma trận nhầm lẫn: hàng là nhãn thực tế, cột là nhãn dự đoán."""
    if num_classes is None:
        num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for actual, pred in zip(y_true, y_pred):
        cm[int(actual), int(pred)] += 1
    return cm


def eval_cls(y_true, y_pred):
    """Tính Accuracy, Macro Precision, Macro Recall và Macro F1."""
    num_classes = len(CLASS_NAMES)
    cm = build_confusion_matrix(y_true, y_pred, num_classes)
    accuracy = float(np.mean(y_true == y_pred))

    precisions, recalls, f1s = [], [], []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "Accuracy": accuracy,
        "Macro-P": float(np.mean(precisions)),
        "Macro-R": float(np.mean(recalls)),
        "Macro-F1": float(np.mean(f1s)),
    }


# ==============================================================================
# CÁC HÀM ĐÁNH GIÁ HỒI QUY (REGRESSION)
# ==============================================================================
def eval_reg(y_true, y_pred):
    """Tính MAE, RMSE và R^2."""
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"MAE": mae, "RMSE": rmse, "R2": r2}
