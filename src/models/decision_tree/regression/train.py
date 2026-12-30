import json
import pickle
import pandas as pd

from src.models.decision_tree.cart import CART

from src.models.decision_tree.common import (
    FEATURES,
    SPLITS,
    load_data,
    parse_args,
    paths
)

from src.models.decision_tree.metrics import (
    regression_metrics
)


def main():
    args = parse_args()

    datasets = load_data(
        args.data_dir,
        "aqi"
    )

    results_dir, models_dir = paths(
        "regression",
        args.max_depth
    )

    _, X_train, y_train = datasets["train"]

    model = CART(
        task="regression",
        max_depth=args.max_depth,
        feature_names=FEATURES
    )

    model.fit(X_train, y_train)

    with open(models_dir / "from_scratch.pkl", "wb") as f:
        pickle.dump(model, f)

    tree = model.format_tree()

    print("\n===== DECISION TREE REGRESSION =====")
    print(tree)

    (results_dir / "tree.txt").write_text(
        tree,
        encoding="utf-8"
    )

    metrics = []

    for split in SPLITS:
        df, X, y = datasets[split]

        y_pred = model.predict(X)

        scores = regression_metrics(
            y,
            y_pred
        )

        metrics.append({
            "Dataset": split,
            "Samples": len(y),
            **scores
        })

        predictions = df[["datetime"]].copy()

        predictions["Actual"] = y
        predictions["Predicted"] = y_pred
        predictions["Error"] = y - y_pred
        predictions["Absolute_Error"] = abs(y - y_pred)

        predictions.to_csv(
            results_dir / f"predictions_{split}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\n===== {split.upper()} =====")

        for metric, value in scores.items():
            print(f"{metric}: {value:.6f}")

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        results_dir / "metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    config = {
        "task": "regression",
        "algorithm": "CART from scratch",
        "dataset": str(args.data_dir),
        "target": "aqi",
        "features": FEATURES,
        "n_features": len(FEATURES),
        "max_depth": args.max_depth,
        "criterion": "mse",
        "scaled": False
    }

    (results_dir / "config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n===== EVALUATION RESULTS =====")

    print(
        metrics_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nResults: {results_dir}")
    print(f"Saved model: {models_dir}")


if __name__ == "__main__":
    main()