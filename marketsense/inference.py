"""CPU inference for the frozen Model B v2 XGBoost artifact bundle."""
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
import xgboost as xgb


class FrozenDirectionModel:
    def __init__(self, artifact_dir: Path, model_name: str):
        if model_name not in {"E0", "B2"}:
            raise ValueError("Choose E0 (technical only) or B2 (technical and sentiment).")
        root = Path(artifact_dir)
        self.name = model_name
        self.metadata = json.loads((root / "inference_manifest.json").read_text(encoding="utf-8"))[model_name]
        model_path = root / self.metadata["file"]
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.metadata["sha256"]:
            raise ValueError("Model checksum mismatch.")
        self.model = xgb.Booster()
        self.model.load_model(model_path)
        self.model.set_param({"nthread": 1, "device": "cpu"})
        self.features = self.metadata["features"]
        if self.model.feature_names != self.features or self.model.num_boosted_rounds() != self.metadata["rounds"]:
            raise ValueError("Model does not match the ordered schema or frozen boosting rounds.")

    def predict(self, symbol: str, prediction_timestamp: datetime, features: Mapping,
                *, sentiment_ready: bool = False, top_k: int = 5) -> dict:
        """Score features available at the supplied timezone-aware prediction cutoff."""
        if not symbol.strip() or prediction_timestamp.utcoffset() is None:
            raise ValueError("Provide a stock symbol and a timezone-aware prediction timestamp.")
        if self.name == "B2" and not sentiment_ready:
            raise ValueError("B2 requires verified processed sentiment. Explicitly select E0 when it is unavailable.")
        if set(features) != set(self.features):
            raise ValueError("Provide exactly the features defined in the model schema.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        values = np.asarray([[features[name] for name in self.features]], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Provide finite features; use the documented sentiment count and presence semantics.")
        row = xgb.DMatrix(values, feature_names=self.features, nthread=1)
        score = float(self.model.predict(row)[0])
        contributions = self.model.predict(row, pred_contribs=True)[0]
        order = np.argsort(-np.abs(contributions[:-1]), kind="stable")[:top_k]
        raw_margin = float(self.model.predict(row, output_margin=True)[0])
        if not math.isclose(sum(map(float, contributions)), raw_margin, rel_tol=1e-5, abs_tol=1e-5):
            raise RuntimeError("TreeSHAP contributions do not reconstruct the model margin.")
        threshold = self.metadata["threshold"]
        return {
            "symbol": symbol.strip().upper(),
            "prediction_timestamp": prediction_timestamp.isoformat(),
            "horizon_sessions": 5,
            "predicted_direction": "up" if score >= threshold else "down_or_flat",
            "probability_up": score,
            "model_version": self.metadata["model_version"],
            "model": self.name,
            "technical_only": self.name == "E0",
            "shap_output_space": "raw_log_odds",
            "shap_baseline": float(contributions[-1]),
            "top_shap_features": [
                {"feature": self.features[i], "value": float(values[0, i]), "contribution": float(contributions[i])}
                for i in order
            ],
        }
