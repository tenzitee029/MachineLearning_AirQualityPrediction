import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

FEATURES = [
    "co",
    "no",
    "no2",
    "o3",
    "so2",
    "pm2_5",
    "pm10",
    "nh3",
    "temperature_C",
    "humidity_%",
    "rain_mm",
    "wind_speed_kmh",
    "is_event_anomaly"
]

CLASS_ORDER = [
    "Tốt",
    "Trung bình",
    "Kém",
    "Xấu",
    "Rất xấu",
    "Nguy hại"
]

SPLITS = ("train", "val", "test")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-depth",
        type=int,
        default=1
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "unscaled"
    )

    args = parser.parse_args()

    if args.max_depth < 1:
        parser.error("--max-depth must be >= 1")

    return args


def load_data(data_dir, target):
    datasets = {}

    for split in SPLITS:
        path = data_dir / f"{split}.csv"

        df = pd.read_csv(path)

        X = df[FEATURES].astype(float)
        y = df[target]

        datasets[split] = (df, X, y)

    return datasets


def paths(task, depth):
    run_name = f"depth_{depth}_unscaled"

    results = (
        ROOT / "results" / "decision_tree" / task / run_name
    )

    models = (
        ROOT / "saved_models" / "decision_tree" / task / run_name
    )

    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    return results, models