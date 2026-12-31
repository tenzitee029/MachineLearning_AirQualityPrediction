import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "saved_models"

MODEL_PATHS = {
    "decision_tree": {
        "classification": MODEL_DIR / "decision_tree/classification/decision_tree_classifier.pkl",
        "regression": MODEL_DIR / "decision_tree/regression/decision_tree_regressor.pkl"
    },
    "random_forest": {
        "classification": MODEL_DIR / "random_forest/rf_classifier.pkl",
        "regression": MODEL_DIR / "random_forest/rf_regressor.pkl"
    },
    "knn": {
        "classification": MODEL_DIR / "knn/knn_classifier.pkl",
        "regression": MODEL_DIR / "knn/knn_regressor.pkl"
    }
}


def load_model(model_path):
    with open(model_path, "rb") as file:
        return pickle.load(file)


def load_models():
    models = {}

    for name, paths in MODEL_PATHS.items():
        models[name] = {
            "classification": load_model(paths["classification"]),
            "regression": load_model(paths["regression"])
        }

    return models


def load_scaler():
    return load_model(MODEL_DIR / "scaler_params.pkl")