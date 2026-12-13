"""Tests for the ChurnGuard engine plus Flask routes."""

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from churn_engine import SAMPLE_CUSTOMERS, ChurnModel, generate_dataset, validate_customer


@pytest.fixture(scope="module")
def model():
    return ChurnModel()


def test_dataset_is_reproducible_with_real_churn():
    first = generate_dataset(rows=300)
    second = generate_dataset(rows=300)
    assert first == second
    churned = sum(row["churned"] for row in generate_dataset())
    assert 400 < churned < 1600  # a realistic minority churns


def test_model_beats_chance_by_a_wide_margin(model):
    assert model.metrics["roc_auc"] > 0.78
    assert model.metrics["accuracy"] > 0.72
    assert set(model.comparison) == {"Logistic Regression", "Random Forest"}


def test_high_risk_sample_scores_far_above_loyal_sample(model):
    high = model.predict_one(SAMPLE_CUSTOMERS["high_risk"])
    loyal = model.predict_one(SAMPLE_CUSTOMERS["loyal"])
    watch = model.predict_one(SAMPLE_CUSTOMERS["watch"])
    assert high["risk"] == "High"
    assert high["churn_probability"] > 0.8
    assert loyal["risk"] == "Low"
    assert loyal["churn_probability"] < 0.1
    assert watch["risk"] == "Medium"


def test_drivers_explain_the_prediction(model):
    high = model.predict_one(SAMPLE_CUSTOMERS["high_risk"])
    titles = [d["title"] for d in high["drivers"]["risk"]]
    assert "Month-to-month contract" in titles
    loyal = model.predict_one(SAMPLE_CUSTOMERS["loyal"])
    assert loyal["drivers"]["protective"]


def test_validation_rejects_bad_input():
    bad = dict(SAMPLE_CUSTOMERS["loyal"], satisfaction=99)
    with pytest.raises(ValueError):
        validate_customer(bad)
    bad = dict(SAMPLE_CUSTOMERS["loyal"], contract="Lifetime")
    with pytest.raises(ValueError):
        validate_customer(bad)
    bad = dict(SAMPLE_CUSTOMERS["loyal"])
    del bad["tenure_months"]
    with pytest.raises(ValueError):
        validate_customer(bad)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["CHURNGUARD_DB"] = str(tmp_path_factory.mktemp("db") / "test.db")
    import app as churn_app

    churn_app.app.config["TESTING"] = True
    return churn_app.app.test_client()


def test_routes(client):
    assert client.get("/").status_code == 200

    summary = client.get("/api/summary").get_json()
    assert summary["dataset_rows"] == 4000
    assert summary["metrics"]["roc_auc"] > 0.78

    result = client.post("/api/predict", json=SAMPLE_CUSTOMERS["high_risk"])
    assert result.status_code == 200
    assert result.get_json()["risk"] == "High"

    bad = client.post("/api/predict", json={"tenure_months": 3})
    assert bad.status_code == 400

    sample = client.get("/api/sample.csv")
    assert sample.status_code == 200
    batch = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(sample.data), "customers.csv")},
        content_type="multipart/form-data",
    )
    assert batch.status_code == 200
    payload = batch.get_json()
    assert payload["count"] == 6
    chances = [r["churn_probability"] for r in payload["results"]]
    assert chances == sorted(chances, reverse=True)

    not_csv = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert not_csv.status_code == 400

    history = client.get("/api/history").get_json()["history"]
    assert len(history) >= 7
    assert client.get("/api/history.csv").status_code == 200
