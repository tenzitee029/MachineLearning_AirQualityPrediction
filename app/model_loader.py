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
        "multitask": MODEL_DIR / "random_forest/rf_multitask.pkl"
    }
}


def load_model(model_path):
    with open(model_path, "rb") as file:
        return pickle.load(file)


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
