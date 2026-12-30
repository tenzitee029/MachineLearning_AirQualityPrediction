import json
import pickle
import pandas as pd

from src.models.decision_tree.cart import CART

from src.models.decision_tree.common import (
    FEATURES,
    CLASS_ORDER,
    SPLITS,
    load_data,
    parse_args,
    paths
)

from src.models.decision_tree.metrics import (
    classification_metrics,
    classification_report,
    confusion_matrix
)


def main():
    args = parse_args()

    datasets = load_data(
        args.data_dir,
        "category"
    )

    results_dir, models_dir = paths(
        "classification",
        args.max_depth
    )

    _, X_train, y_train = datasets["train"]

    model = CART(
        task="classification",
        max_depth=args.max_depth,
        feature_names=FEATURES,
        class_order=CLASS_ORDER
    )

    model.fit(X_train, y_train)

    with open(models_dir / "from_scratch.pkl", "wb") as f:
        pickle.dump(model, f)

    tree = model.format_tree()

    print("\n===== DECISION TREE CLASSIFICATION =====")
    print(tree)

    (results_dir / "tree.txt").write_text(
        tree,
        encoding="utf-8"
    )

    metrics = []

    for split in SPLITS:
        df, X, y = datasets[split]

        y_pred = model.predict(X)

        scores = classification_metrics(
            y,
            y_pred,
            CLASS_ORDER
        )

        metrics.append({
            "Dataset": split,
            "Samples": len(y),
            **scores
        })

        predictions = df[["datetime"]].copy()

        predictions["Actual"] = y
        predictions["Predicted"] = y_pred

        predictions.to_csv(
            results_dir / f"predictions_{split}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        matrix = confusion_matrix(
            y,
            y_pred,
            CLASS_ORDER
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=CLASS_ORDER,
            columns=CLASS_ORDER
        )

        matrix_df.to_csv(
            results_dir / f"confusion_matrix_{split}.csv",
            encoding="utf-8-sig"
        )

        report = classification_report(
            y,
            y_pred,
            CLASS_ORDER
        )

        report_df = pd.DataFrame(report)

        report_df.to_csv(
            results_dir / f"report_{split}.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\n===== {split.upper()} =====")

        print("\nConfusion Matrix:")
        print(matrix_df)

        print("\nClassification Report:")
        print(
            report_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        results_dir / "metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    config = {
        "task": "classification",
        "algorithm": "CART from scratch",
        "dataset": str(args.data_dir),
        "target": "category",
        "features": FEATURES,
        "n_features": len(FEATURES),
        "max_depth": args.max_depth,
        "criterion": "gini",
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