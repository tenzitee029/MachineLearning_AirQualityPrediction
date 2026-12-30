import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pickle
import pandas as pd

from src.models.decision_tree.cart import CART

from src.models.decision_tree.common import (
    ROOT,
    FEATURES,
    CLASS_ORDER
)

DATA_PATH = ROOT / "data" / "unscaled" / "train.csv"

MODEL_DIR = ROOT / "saved_models" / "decision_tree"


def train_classification():

    df = pd.read_csv(DATA_PATH)

    X_train = df[FEATURES].astype(float)
    y_train = df["category"]

    model = CART(
        task="classification",
        max_depth=None,
        feature_names=FEATURES,
        class_order=CLASS_ORDER
    )

    model.fit(X_train, y_train)

    output_dir = MODEL_DIR / "classification"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = output_dir / "decision_tree_classifier.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print("Classification training completed!")
    print(f"Max Depth: {model.max_depth}")
    print(f"Model saved: {model_path}")

    return model


def train_regression():

    df = pd.read_csv(DATA_PATH)

    X_train = df[FEATURES].astype(float)
    y_train = df["aqi"]

    model = CART(
        task="regression",
        max_depth=None,
        feature_names=FEATURES
    )

    model.fit(X_train, y_train)

    output_dir = MODEL_DIR / "regression"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = output_dir / "decision_tree_regressor.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print("Regression training completed!")
    print(f"Max Depth: {model.max_depth}")
    print(f"Model saved: {model_path}")

    return model


def train_models():

    classification_model = train_classification()

    regression_model = train_regression()

    return classification_model, regression_model


if __name__ == "__main__":

    train_models()