import time
import numpy as np

from app.model_loader import load_scaler
from src.models.decision_tree.common import FEATURES
from src.models.random_forest.metrics import CLASS_NAMES


MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "K-Nearest Neighbors"
}

SCALER_PARAMS = load_scaler()


def prepare_input(features):
    if not isinstance(features, dict):
        raise ValueError("Dữ liệu đầu vào không hợp lệ")

    if set(features) != set(FEATURES):
        raise ValueError("Phải nhập đúng 13 đặc trưng")

    X = np.array(
        [[features[name] for name in FEATURES]],
        dtype=float
    )

    if not np.isfinite(X).all():
        raise ValueError("Dữ liệu chứa giá trị không hợp lệ")

    if features["is_event_anomaly"] not in (0, 1):
        raise ValueError("Sự kiện bất thường chỉ nhận 0 hoặc 1")

    return X


def normalize_input(X):
    X_scaled = X.copy()

    for i, name in enumerate(FEATURES):

        if name == "is_event_anomaly":
            continue

        params = SCALER_PARAMS[name]

        c_min = params["min"]
        c_max = params["max"]

        denom = c_max - c_min if c_max != c_min else 1.0

        X_scaled[:, i] = (
            X_scaled[:, i] - c_min
        ) / denom

    return X_scaled


def predict_air_quality(models, model_name, features):
    if model_name not in models:
        raise ValueError("Mô hình chưa sẵn sàng")

    X = prepare_input(features)

    classifier = models[model_name]["classification"]
    regressor = models[model_name]["regression"]

    start = time.perf_counter()

    if model_name == "decision_tree":
        aqi = float(regressor.predict(X, max_depth=15)[0])
        category = str(classifier.predict(X, max_depth=5)[0])

    elif model_name == "random_forest":
        aqi = float(regressor.predict(X)[0])

        class_id = int(classifier.predict(X)[0])
        category = CLASS_NAMES[class_id]

    elif model_name == "knn":
        X_scaled = normalize_input(X)

        aqi = float(regressor.predict(X_scaled)[0])

        class_id = int(classifier.predict(X_scaled)[0])
        category = CLASS_NAMES[class_id]

    else:
        raise ValueError("Thuật toán chưa được hỗ trợ")

    inference_time = (time.perf_counter() - start) * 1000

    return {
        "model": model_name,
        "model_name": MODEL_NAMES[model_name],
        "regression": {
            "aqi": aqi
        },
        "classification": {
            "category": category
        },
        "inference_time_ms": round(inference_time, 2)
    }