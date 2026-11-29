
import numpy as np
from fastapi.testclient import TestClient

import mp285.api as api


client = TestClient(api.app)


def valid_payload():
    return {
        "rainfall_mm": 100,
        "fertilizer_kg": 50,
        "sowing_delay_days": 5,
        "irrigation_count": 3,
        "soil_ph": 7,
        "farm_acres": 2,
        "seed_variety": "HD-2967",
        "tehsil": "Example",
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["service"] == "MP285 Wheat Yield Prediction API"


def test_predict_returns_prediction(monkeypatch, tmp_path):
    class FakeModel:
        def predict(self, dataframe):
            assert dataframe.shape == (1, 8)
            return np.array([42.5])

    model_file = tmp_path / "model.joblib"
    model_file.touch()

    monkeypatch.setattr(api, "MODEL_PATH", model_file)
    monkeypatch.setattr(api, "model", FakeModel())

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.json()["predicted_yield_qtl_per_acre"] == 42.5


def test_predict_accepts_unknown_irrigation_sentinel(
    monkeypatch, tmp_path
):
    class FakeModel:
        def predict(self, dataframe):
            assert dataframe["irrigation_count"].isna().all()
            return np.array([40.0])

    model_file = tmp_path / "model.joblib"
    model_file.touch()

    monkeypatch.setattr(api, "MODEL_PATH", model_file)
    monkeypatch.setattr(api, "model", FakeModel())

    payload = valid_payload()
    payload["irrigation_count"] = -1

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_yield_qtl_per_acre"] == 40.0


def test_predict_rejects_negative_rainfall():
    payload = valid_payload()
    payload["rainfall_mm"] = -10

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_invalid_ph():
    payload = valid_payload()
    payload["soil_ph"] = 20

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_missing_fields():
    response = client.post("/predict", json={"rainfall_mm": 100})

    assert response.status_code == 422


def test_predict_rejects_unknown_seed_variety():
    payload = valid_payload()
    payload["seed_variety"] = "UNKNOWN"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_503_when_model_missing(monkeypatch, tmp_path):
    missing_model = tmp_path / "missing_model.joblib"

    monkeypatch.setattr(api, "MODEL_PATH", missing_model)
    monkeypatch.setattr(api, "model", None)

    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 503
    assert response.json()["detail"] == "Champion model is not available yet."


def test_predict_writes_json_log(monkeypatch, tmp_path, caplog):
    import json
    import logging

    class FakeModel:
        def predict(self, dataframe):
            return np.array([42.5])

    model_file = tmp_path / "model.joblib"
    model_file.touch()

    monkeypatch.setattr(api, "MODEL_PATH", model_file)
    monkeypatch.setattr(api, "model", FakeModel())

    with caplog.at_level(logging.INFO, logger="mp285.api"):
        response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200

    record = json.loads(caplog.records[-1].getMessage())
    assert record["event"] == "prediction"
    assert record["status"] == 200
    assert record["prediction"] == 42.5
    assert record["input"]["seed_variety"] == "HD-2967"
    assert "request_id" in record
    assert "latency_ms" in record
    assert "timestamp" in record
