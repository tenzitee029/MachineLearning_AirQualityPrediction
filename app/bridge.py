import pandas as pd

from app.model_loader import ROOT, load_models
from app.predict import FEATURES, MODEL_NAMES, predict_air_quality
from src.models.random_forest.metrics import CLASS_NAMES


class AppAPI:

    def __init__(self):
        self._models = load_models()

    def get_models(self):
        return {
            "models": [
                {
                    "id": name,
                    "name": display_name,
                    "available": name in self._models
                }
                for name, display_name in MODEL_NAMES.items()
            ]
        }

    def get_samples(self):
        df = pd.read_csv(ROOT / "data/unscaled/test.csv")

        samples = []

        for category in CLASS_NAMES:
            rows = df[df["category"] == category]

            if rows.empty:
                continue

            row = rows.iloc[0]

            features = {
                name: float(row[name])
                for name in FEATURES
            }

            features["is_event_anomaly"] = int(
                features["is_event_anomaly"]
            )

            samples.append({
                "label": f"Mẫu Test #{len(samples) + 1}",
                "features": features
            })

        return {"samples": samples}

    def predict(self, payload):
        try:
            result = predict_air_quality(
                self._models,
                payload["model"],
                payload["features"]
            )

            return {
                "success": True,
                "data": result
            }

        except (ValueError, TypeError, KeyError, OverflowError) as error:
            return {
                "success": False,
                "error": str(error)
            }