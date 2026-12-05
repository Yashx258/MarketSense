import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pytest

pytest.importorskip("xgboost")
from marketsense import inference


class StubBooster:
    feature_names = ["a", "b"]

    def load_model(self, path):
        pass

    def set_param(self, params):
        assert params["device"] == "cpu"

    def num_boosted_rounds(self):
        return 2

    def predict(self, row, *, pred_contribs=False, output_margin=False):
        if pred_contribs:
            return np.array([[0.3, -0.1, 0.1]])
        return np.array([0.3 if output_margin else 0.574])


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(inference.xgb, "Booster", StubBooster)
    monkeypatch.setattr(inference.xgb, "DMatrix", lambda values, **kwargs: values)
    weights = b"test artifact"
    (tmp_path / "test.ubj").write_bytes(weights)
    record = dict(file="test.ubj", sha256=hashlib.sha256(weights).hexdigest(), features=["a", "b"],
                  rounds=2, threshold=0.6, model_version="test")
    (tmp_path / "inference_manifest.json").write_text(json.dumps({"E0": record, "B2": record}))
    return tmp_path


def test_json_response_uses_frozen_threshold_and_feature_order(model_dir):
    model = inference.FrozenDirectionModel(model_dir, "E0")
    response = model.predict(" abc ", datetime.now(timezone.utc), {"b": 2, "a": 1}, top_k=1)
    assert response["symbol"] == "ABC"
    assert response["horizon_sessions"] == 5
    assert response["technical_only"] is True
    assert response["predicted_direction"] == "down_or_flat"
    assert response["top_shap_features"] == [{"feature": "a", "value": 1.0, "contribution": 0.3}]
    json.dumps(response, allow_nan=False)


def test_b2_requires_explicit_sentiment_availability_and_finite_features(model_dir):
    model = inference.FrozenDirectionModel(model_dir, "B2")
    now = datetime.now(timezone.utc)
    with pytest.raises(ValueError, match="processed sentiment"):
        model.predict("ABC", now, {"a": 0, "b": 0})
    with pytest.raises(ValueError, match="finite features"):
        model.predict("ABC", now, {"a": np.nan, "b": 0}, sentiment_ready=True)
    assert model.predict("ABC", now, {"a": 0, "b": 0}, sentiment_ready=True)["technical_only"] is False
