import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.decision_tree.common import ROOT

BASE = ROOT / "results" / "decision_tree"

CLS_BASE = BASE / "classification"
REG_BASE = BASE / "regression"

CLS_DEPTH = json.loads(
    (CLS_BASE / "best_depth_unscaled.json").read_text(
        encoding="utf-8"
    )
)["best_depth"]

REG_DEPTH = json.loads(
    (REG_BASE / "best_depth_unscaled.json").read_text(
        encoding="utf-8"
    )
)["best_depth"]

CLS = CLS_BASE / f"depth_{CLS_DEPTH}_unscaled"
REG = REG_BASE / f"depth_{REG_DEPTH}_unscaled"

OUTPUT = BASE / "charts_unscaled"

OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

NAMES = {
    "train": "Train",
    "val": "Validation",
    "test": "Test"
}

COLORS = {
    "train": "#2563EB",
    "val": "#F59E0B",
    "test": "#16A34A"
}


def save_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def classification_comparison():
    df = pd.read_csv(
        CLS / "metrics.csv"
    ).set_index("Dataset")

    metrics = [
        "Accuracy",
        "Precision_micro",
        "Precision_macro",
        "Precision_weighted",
        "Recall_micro",
        "Recall_macro",
        "Recall_weighted",
        "F1_micro",
        "F1_macro",
        "F1_weighted"
    ]

    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(13, 8))

    width = 0.25

    for i, split in enumerate(SPLITS):
        ax.barh(
            x + (i - 1) * width,
            df.loc[split, metrics].astype(float),
            height=width,
            label=NAMES[split],
            color=COLORS[split]
        )

    ax.set_yticks(x)
    ax.set_yticklabels(metrics)
    ax.invert_yaxis()

    ax.set_xlim(0, 1.05)

    ax.set_xlabel("Score")

    ax.set_title(
        f"Decision Tree Classification - Depth {CLS_DEPTH}"
    )

    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "01_classification_comparison.png"
    )


def confusion_matrices():
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 6)
    )

    for ax, split in zip(axes, SPLITS):
        df = pd.read_csv(
            CLS / f"confusion_matrix_{split}.csv",
            index_col=0
        )

        matrix = df.to_numpy()

        ax.imshow(matrix, cmap="Blues")

        ax.set_xticks(range(len(df.columns)))
        ax.set_yticks(range(len(df.index)))

        ax.set_xticklabels(
            df.columns,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(df.index)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = (
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )

                ax.text(
                    j,
                    i,
                    matrix[i, j],
                    ha="center",
                    va="center",
                    color=color
                )

        ax.set_title(NAMES[split])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Decision Tree - Confusion Matrices")

    save_figure(
        fig,
        "02_confusion_matrices.png"
    )


def regression_comparison():
    df = pd.read_csv(
        REG / "metrics.csv"
    ).set_index("Dataset")

    metrics = [
        "MAE",
        "MSE",
        "RMSE",
        "R2"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8)
    )

    for ax, metric in zip(axes.flat, metrics):
        values = [
            df.loc[split, metric]
            for split in SPLITS
        ]

        bars = ax.bar(
            [NAMES[split] for split in SPLITS],
            values,
            color=[COLORS[split] for split in SPLITS]
        )

        ax.bar_label(
            bars,
            fmt="%.6f",
            padding=3
        )

        if metric == "R2":
            ax.set_ylim(
                min(0, min(values)),
                1.15
            )

        else:
            ax.set_ylim(
                0,
                max(values) * 1.25 + 0.001
            )

        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        f"Decision Tree Regression - Depth {REG_DEPTH}"
    )

    save_figure(
        fig,
        "03_regression_comparison.png"
    )


def regression_predictions():
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    datasets = {
        split: pd.read_csv(
            REG / f"predictions_{split}.csv"
        )
        for split in SPLITS
    }

    minimum = min(
        min(df["Actual"].min(), df["Predicted"].min())
        for df in datasets.values()
    )

    maximum = max(
        max(df["Actual"].max(), df["Predicted"].max())
        for df in datasets.values()
    )

    for ax, split in zip(axes, SPLITS):
        df = datasets[split]

        actual = df["Actual"]
        predicted = df["Predicted"]

        ax.scatter(
            actual,
            predicted,
            s=10,
            alpha=0.4,
            color=COLORS[split]
        )

        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            "--",
            color="red",
            label="Perfect prediction"
        )

        ax.set_xlim(minimum, maximum)
        ax.set_ylim(minimum, maximum)

        ax.set_aspect("equal", adjustable="box")

        ax.set_title(NAMES[split])
        ax.set_xlabel("Actual AQI")
        ax.set_ylabel("Predicted AQI")

        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle("Actual AQI vs Predicted AQI")

    save_figure(
        fig,
        "04_regression_predictions.png"
    )


def classification_tuning():
    df = pd.read_csv(
        CLS_BASE / "tuning_unscaled.csv"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    metrics = ["Accuracy", "F1_macro"]

    for ax, metric in zip(axes, metrics):
        ax.plot(
            df["Depth"],
            df[f"Train_{metric}"],
            marker="o",
            color=COLORS["train"],
            label="Train"
        )

        ax.plot(
            df["Depth"],
            df[f"Val_{metric}"],
            marker="s",
            color=COLORS["val"],
            label="Validation"
        )

        ax.axvline(
            x=CLS_DEPTH,
            color="green",
            linestyle="--",
            label=f"Best depth = {CLS_DEPTH}"
        )

        ax.set_xlabel("Max Depth")
        ax.set_ylabel(metric)

        ax.set_xticks(df["Depth"])

        ax.set_title(metric)

        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle("Classification - Depth Tuning")

    save_figure(
        fig,
        "05_classification_tuning.png"
    )


def regression_tuning():
    df = pd.read_csv(
        REG_BASE / "tuning_unscaled.csv"
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    metrics = [
        "MAE",
        "MSE",
        "RMSE",
        "R2"
    ]

    for ax, metric in zip(axes.flat, metrics):
        ax.plot(
            df["Depth"],
            df[f"Train_{metric}"],
            marker="o",
            color=COLORS["train"],
            label="Train"
        )

        ax.plot(
            df["Depth"],
            df[f"Val_{metric}"],
            marker="s",
            color=COLORS["val"],
            label="Validation"
        )

        ax.axvline(
            x=REG_DEPTH,
            color="green",
            linestyle="--",
            label=f"Best depth = {REG_DEPTH}"
        )

        if metric != "R2":
            values = df[
                [f"Train_{metric}", f"Val_{metric}"]
            ].to_numpy()

            if np.all(values > 0):
                ax.set_yscale("log")

        ax.set_xlabel("Max Depth")
        ax.set_ylabel(metric)

        ax.set_xticks(df["Depth"])
        ax.set_title(metric)

        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle("Regression - Depth Tuning")

    save_figure(
        fig,
        "06_regression_tuning.png"
    )


def regression_errors():
    df = pd.read_csv(
        REG / "predictions_test.csv"
    )

    error = df["Actual"] - df["Predicted"]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        error,
        bins=40,
        color="#2563EB",
        edgecolor="white"
    )

    ax.axvline(
        x=0,
        color="red",
        linestyle="--"
    )

    ax.set_title("Regression - Test Error Distribution")
    ax.set_xlabel("Actual AQI - Predicted AQI")
    ax.set_ylabel("Frequency")

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "07_regression_errors.png"
    )


if __name__ == "__main__":
    classification_comparison()
    confusion_matrices()
    regression_comparison()
    regression_predictions()
    classification_tuning()
    regression_tuning()
    regression_errors()

    print("Visualization completed!")
    print(f"Classification depth: {CLS_DEPTH}")
    print(f"Regression depth: {REG_DEPTH}")
    print(f"Charts saved at: {OUTPUT}")