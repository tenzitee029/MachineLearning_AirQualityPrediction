import json
import pandas as pd

from src.models.decision_tree.cart import CART

from src.models.decision_tree.common import (
    ROOT,
    FEATURES,
    CLASS_ORDER
)

from src.models.decision_tree.metrics import (
    classification_metrics,
    regression_metrics
)

DATA_DIR = ROOT / "data" / "unscaled"

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]


def tune_classification():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    X_train = train_df[FEATURES].astype(float)
    y_train = train_df["category"]

    X_val = val_df[FEATURES].astype(float)
    y_val = val_df["category"]

    results = []

    for depth in DEPTHS:
        model = CART(
            task="classification",
            max_depth=depth,
            feature_names=FEATURES,
            class_order=CLASS_ORDER
        )

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        train_scores = classification_metrics(
            y_train,
            train_pred,
            CLASS_ORDER
        )

        val_scores = classification_metrics(
            y_val,
            val_pred,
            CLASS_ORDER
        )

        results.append({
            "Depth": depth,

            **{
                f"Train_{key}": value
                for key, value in train_scores.items()
            },

            **{
                f"Val_{key}": value
                for key, value in val_scores.items()
            }
        })

    df = pd.DataFrame(results)

    output_dir = (
        ROOT / "results" / "decision_tree" / "classification"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "tuning_unscaled.csv",
        index=False,
        encoding="utf-8-sig"
    )

    best = df.sort_values(
        ["Val_F1_macro", "Depth"],
        ascending=[False, True]
    ).iloc[0]

    best_depth = int(best["Depth"])

    config = {
        "task": "classification",
        "criterion": "Val_F1_macro",
        "best_depth": best_depth,
        "best_score": float(best["Val_F1_macro"])
    }

    (output_dir / "best_depth_unscaled.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    print("\n===== CLASSIFICATION TUNING =====")

    columns = [
        "Depth",
        "Train_Accuracy",
        "Val_Accuracy",
        "Train_F1_macro",
        "Val_F1_macro"
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nBest classification depth: {best_depth}")
    print(f"Best validation F1 Macro: {best['Val_F1_macro']:.6f}")


def tune_regression():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    X_train = train_df[FEATURES].astype(float)
    y_train = train_df["aqi"]

    X_val = val_df[FEATURES].astype(float)
    y_val = val_df["aqi"]

    results = []

    for depth in DEPTHS:
        model = CART(
            task="regression",
            max_depth=depth,
            feature_names=FEATURES
        )

        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        train_scores = regression_metrics(
            y_train,
            train_pred
        )

        val_scores = regression_metrics(
            y_val,
            val_pred
        )

        results.append({
            "Depth": depth,

            **{
                f"Train_{key}": value
                for key, value in train_scores.items()
            },

            **{
                f"Val_{key}": value
                for key, value in val_scores.items()
            }
        })

    df = pd.DataFrame(results)

    output_dir = (
        ROOT / "results" / "decision_tree" / "regression"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "tuning_unscaled.csv",
        index=False,
        encoding="utf-8-sig"
    )

    best = df.sort_values(
        ["Val_MSE", "Depth"],
        ascending=[True, True]
    ).iloc[0]

    best_depth = int(best["Depth"])

    config = {
        "task": "regression",
        "criterion": "Val_MSE",
        "best_depth": best_depth,
        "best_score": float(best["Val_MSE"])
    }

    (output_dir / "best_depth_unscaled.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    print("\n===== REGRESSION TUNING =====")

    columns = [
        "Depth",
        "Train_MSE",
        "Val_MSE",
        "Val_MAE",
        "Val_RMSE",
        "Val_R2"
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nBest regression depth: {best_depth}")
    print(f"Best validation MSE: {best['Val_MSE']:.6f}")


if __name__ == "__main__":
    print(f"Dataset: {DATA_DIR}")
    print(f"Number of features: {len(FEATURES)}")

    tune_classification()
    tune_regression()

    print("\nTuning completed!")