import time
import numpy as np

from src.models.decision_tree.common import FEATURES
from src.models.random_forest.metrics import CLASS_NAMES


MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "K-Nearest Neighbors"
}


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


def predict_air_quality(models, model_name, features):
    if model_name not in models:
        raise ValueError("Mô hình chưa sẵn sàng")

    X = prepare_input(features)

    start = time.perf_counter()

    if model_name == "decision_tree":
        classifier = models[model_name]["classification"]
        regressor = models[model_name]["regression"]
        aqi = float(regressor.predict(X, max_depth=15)[0])
        category = str(classifier.predict(X, max_depth=5)[0])

    elif model_name == "random_forest":
        pred_cls, pred_reg = models[model_name]["multitask"].predict(X)
        aqi = float(pred_reg[0])
        category = CLASS_NAMES[int(pred_cls[0])]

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
