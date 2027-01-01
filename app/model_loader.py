import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "saved_models"
SCALER_PATH = MODEL_DIR / "scaler_params.pkl"

MODEL_PATHS = {
    "decision_tree": {
        "multitask": MODEL_DIR / "decision_tree/dt_multitask.pkl"
    },
    "random_forest": {
        "multitask": MODEL_DIR / "random_forest/rf_multitask.pkl"
    },
    "knn": {
        "multitask": MODEL_DIR / "knn/knn_multitask.pkl"
    }
}


def load_model(model_path):
    with open(model_path, "rb") as file:
        return pickle.load(file)


def load_scaler():
    return load_model(SCALER_PATH)


def load_models():
    models = {}

    for name, paths in MODEL_PATHS.items():
        if "multitask" in paths:
            models[name] = {
                "multitask": load_model(paths["multitask"])
            }
        else:
            models[name] = {
                "classification": load_model(paths["classification"]),
                "regression": load_model(paths["regression"])
            }

    return models