import json
import shutil
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from marketsense import api
from marketsense.api_data import closing_time, stock_rows
from marketsense.api_prediction import DEFAULT_ARTIFACTS, load_model, technical_inputs
from marketsense.db.models import Base, NewsArticle, NewsArticleStock, PriceHistory, SentimentFeature, Stock
from marketsense.features.model_a import FEATURES, _features_for_stock
from marketsense.features.technical import compute_indicators
from marketsense.sentiment.processor import MODEL_NAME

DAYS = pd.bdate_range("2025-01-01", periods=90)
FINAL = DAYS[-1].date()
PRIOR = DAYS[-2].date()
UTC = timezone.utc


@pytest.fixture
def engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def client(engine, monkeypatch):
    def session():
        with Session(engine) as db:
            yield db

    with Session(engine) as db:
        db.add_all([Stock(stock_id=1, symbol="AAA", company_name="Alpha"),
                    Stock(stock_id=2, symbol="BBB", company_name="Beta"),
                    Stock(stock_id=3, symbol="EMPTY")])
        db.flush()
        for i, day in reversed(list(enumerate(DAYS.date))):
            close = 100 + i % 7 + i / 3 if day != FINAL else 900
            created = closing_time(day).astimezone(UTC)
            if day == FINAL:
                created -= timedelta(minutes=1)
            db.add(PriceHistory(stock_id=1, trading_date=day, open=close - 1, high=close + 2, low=close - 2,
                                close=close, volume=10000 + i, created_at=created))
        cutoff = closing_time(PRIOR).astimezone(UTC)
        for i, published in enumerate([cutoff - timedelta(minutes=1), cutoff, cutoff + timedelta(seconds=1)], 1):
            db.add(NewsArticle(news_id=i, headline=f"Headline {i}", article_text="First paragraph.\nSecond.",
                               stock_id=1 if i != 1 else None, source="Fixture", published_at=published,
                               retrieved_at=published, created_at=published,
                               relevance_status="include"))
        db.add(NewsArticle(news_id=4, headline="Date only", source="Fixture", stock_id=2,
                           published_date=PRIOR, time_precision="date_only"))
        db.flush()
        db.add(NewsArticleStock(news_id=1, stock_id=1))
        db.add(NewsArticleStock(news_id=1, stock_id=2))
        for news_id, variant in [(1, "headline_lead"), (2, "headline")]:
            db.add(SentimentFeature(news_id=news_id, positive_score=0.7, neutral_score=0.2, negative_score=0.1,
                                    sentiment_label="positive", model_name=MODEL_NAME, text_variant=variant,
                                    processed_at=cutoff))
        db.commit()
    api.app.dependency_overrides[api.open_session] = session
    monkeypatch.setattr(api, "now", lambda: closing_time(FINAL) + timedelta(hours=1))
    monkeypatch.delenv("API_SENTIMENT_COVERAGE_FROM", raising=False)
    monkeypatch.delenv("API_SENTIMENT_COVERAGE_THROUGH", raising=False)
    monkeypatch.delenv("API_OPERATIONAL_SENTIMENT_COVERAGE_FROM", raising=False)
    monkeypatch.delenv("API_OPERATIONAL_SENTIMENT_COVERAGE_THROUGH", raising=False)
    monkeypatch.setenv("API_ARTIFACT_DIR", str(DEFAULT_ARTIFACTS))
    with TestClient(api.app) as test_client:
        yield test_client
    api.app.dependency_overrides.clear()


def get(client, route, **params):
    return client.get("/api/v1/" + route, params=params)


def test_stock_history_and_schema(client):
    assert [row["symbol"] for row in get(client, "stocks").json()] == ["AAA"]
    detail = get(client, "stocks/aaa").json()
    assert detail["trading_date"] == str(PRIOR) and detail["latest_close"] != 900
    assert get(client, "stocks/EMPTY").json()["change"] is None
    assert get(client, "stocks/MISSING").status_code == 404
    month = get(client, "stocks/AAA/history").json()["observations"]
    year = get(client, "stocks/AAA/history", timeframe="1Y").json()["observations"]
    assert month[0]["rsi"] is not None and month[0]["signal"] is not None
    assert year[0]["rsi"] is None and year[0]["signal"] is None
    assert month == year[-len(month):]
    assert [row["date"] for row in year] == [str(day) for day in DAYS[:-1].date]
    assert get(client, "stocks/AAA/history", timeframe="2M").status_code == 422
    overview = get(client, "overview").json()
    assert overview["stocks_tracked"] == 1
    assert overview["market_breadth"]["advancing"] == 1
    assert overview["kse100"] == {"status": "unavailable", "value": None, "change_percent": None}
    definitions = client.get("/openapi.json").json()["components"]["schemas"]
    assert {"Prediction", "Health", "History", "NewsPage", "Evaluation"} <= definitions.keys()


def test_news_filters_and_summary(client):
    params = {"symbol": "aaa", "start_date": str(PRIOR), "end_date": str(PRIOR)}
    page = get(client, "news", **params, sentiment="positive", page_size=1).json()
    article = page["items"][0]
    assert page["total"] == 1 and article["symbols"] == ["AAA", "BBB"]
    assert article["lead_text"] == "First paragraph."
    assert article["url"] is None and article["sentiment"]["positive_score"] == 0.7
    assert get(client, "news", **params, page_size=1, page=2).json()["items"][0]["article_id"] == 2
    summary = get(client, "sentiment/summary", **params).json()
    assert [summary[k] for k in ("positive", "negative", "neutral", "unscored")] == [1, 0, 0, 2]
    assert get(client, "news", **params, sentiment="unscored").json()["total"] == summary["unscored"]
    headline = get(client, "news", **params, variant="headline", sentiment="positive").json()
    assert headline["items"][0]["article_id"] == 2
    date_only = get(client, "news", symbol="BBB", sentiment="unscored").json()["items"][0]
    assert date_only["published_at"] is None and date_only["published_date"] == str(PRIOR)
    assert get(client, "news", symbol="MISSING").status_code == 404
    assert get(client, "news", start_date="2025-02-01", end_date="2025-01-01").status_code == 422


def test_artifact_integrity_and_evaluation(client, tmp_path, monkeypatch):
    frozen = load_model(DEFAULT_ARTIFACTS, "E0")
    assert frozen.features == FEATURES
    for name in ("inference_manifest.json", "E0_xgboost.ubj"):
        shutil.copy(DEFAULT_ARTIFACTS / name, tmp_path / name)
    artifact = tmp_path / "E0_xgboost.ubj"
    artifact.write_bytes(artifact.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_model(tmp_path, "E0")
    shutil.copy(DEFAULT_ARTIFACTS / artifact.name, artifact)
    manifest = tmp_path / "inference_manifest.json"
    body = json.loads(manifest.read_text())
    body["E0"]["features"].reverse()
    manifest.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="ordered schema"):
        load_model(tmp_path, "E0")
    report = get(client, "models/evaluation").json()["frozen_evaluation"]
    assert report == json.loads((DEFAULT_ARTIFACTS / "final_evaluation.json").read_text())
    monkeypatch.setenv("API_ARTIFACT_DIR", str(tmp_path))
    assert get(client, "models/evaluation").status_code == 503
    assert get(client, "predictions/AAA").status_code == 503


def test_prediction_and_historical_feature_alignment(client, engine, monkeypatch):
    as_of = DAYS[-10].date()
    monkeypatch.setattr(api, "now", lambda: closing_time(FINAL) - timedelta(seconds=1))
    assert get(client, "predictions/AAA", as_of=str(FINAL)).json()["prediction_timestamp"].startswith(str(PRIOR))
    result = get(client, "predictions/AAA", as_of=str(as_of)).json()
    assert result["prediction_timestamp"] == closing_time(as_of).isoformat()
    assert result["model"] == "E0" and result["horizon_sessions"] == 5
    calendar = DAYS[:-1]
    with Session(engine) as db:
        rows = stock_rows(db, db.get(Stock, 1), PRIOR)
    raw = pd.DataFrame([dict(trading_date=pd.Timestamp(bar.trading_date), open=float(bar.open),
                             high=float(bar.high), low=float(bar.low), close=float(bar.close), volume=float(bar.volume))
                        for bar in rows])
    enriched = raw.join(compute_indicators(raw).drop(columns="trading_date")).set_index("trading_date")
    training = _features_for_stock(enriched, calendar, 5, 0.10).loc[pd.Timestamp(as_of), FEATURES]
    past = [bar for bar in rows if bar.trading_date <= as_of]
    trailing = technical_inputs(past, calendar[calendar <= pd.Timestamp(as_of)], "AAA")
    np.testing.assert_allclose(list(trailing.values()), training.to_numpy(dtype=float), rtol=1e-12)
    frozen = load_model(DEFAULT_ARTIFACTS, "E0")
    expected = frozen.predict("AAA", closing_time(as_of), training.to_dict())
    assert result["probability_up"] == expected["probability_up"]
    assert result["top_shap_features"] == expected["top_shap_features"]
    assert result["shap_output_space"] == "raw_log_odds"
    assert result["predicted_direction"] == ("up" if result["probability_up"] >= result["classification_threshold"]
                                              else "down_or_flat")
    assert get(client, "predictions/EMPTY").status_code == 404


def test_b2_cutoff_unscored_stale_and_no_news(client, engine, monkeypatch):
    result = get(client, "predictions/AAA", model="B2").json()
    assert result["requested_model"] == "B2" and result["model"] == "E0" and result["technical_only"]
    assert result["sentiment"]["status"] == "unscored" and result["sentiment"]["market_articles"] == 2
    with Session(engine) as db:
        db.add(SentimentFeature(news_id=2, positive_score=0.1, neutral_score=0.2, negative_score=0.7,
                                sentiment_label="negative", text_variant="headline_lead", model_name=MODEL_NAME,
                                processed_at=closing_time(PRIOR).astimezone(UTC)))
        db.commit()
    assert get(client, "predictions/AAA", model="B2").json()["sentiment"]["status"] == "unverified"
    monkeypatch.setenv("API_OPERATIONAL_SENTIMENT_COVERAGE_FROM", closing_time(DAYS[0].date()).isoformat())
    monkeypatch.setenv("API_OPERATIONAL_SENTIMENT_COVERAGE_THROUGH", closing_time(PRIOR - timedelta(days=1)).isoformat())
    stale = get(client, "predictions/AAA", model="B2").json()
    assert stale["model"] == "E0" and stale["sentiment"]["status"] == "stale"
    monkeypatch.setenv("API_OPERATIONAL_SENTIMENT_COVERAGE_THROUGH", closing_time(PRIOR).isoformat())
    hybrid = get(client, "predictions/AAA", model="B2").json()
    assert hybrid["model"] == "B2" and hybrid["experimental_hybrid"]
    assert hybrid["sentiment"]["status"] == "ready" and hybrid["sentiment"]["company_articles"] == 2
    assert hybrid["sentiment"]["latest_scored_publication_at"] == closing_time(PRIOR).astimezone(UTC).isoformat().replace("+00:00", "Z")
    with Session(engine) as db:
        rows = stock_rows(db, db.get(Stock, 1), PRIOR)
    inputs = technical_inputs(rows, DAYS[:-1], "AAA")
    for scope, flag in (("market", "has_news"), ("company", "has_company_news")):
        for width in (1, 3, 5):
            for key, value in {"pos": 0.4, "neg": 0.4, "neu": 0.2, "net_sentiment": 0, "news_count": 2}.items():
                inputs[f"hl_lead_{scope}_{key}_{width}d"] = value
            inputs[f"hl_lead_{flag}_{width}d"] = 1
    expected = load_model(DEFAULT_ARTIFACTS, "B2").predict("AAA", closing_time(PRIOR), inputs, sentiment_ready=True)
    assert hybrid["probability_up"] == expected["probability_up"]
    monkeypatch.setenv("API_SENTIMENT_COVERAGE_FROM", closing_time(DAYS[0].date()).isoformat())
    monkeypatch.setenv("API_SENTIMENT_COVERAGE_THROUGH", closing_time(PRIOR).isoformat())
    empty = get(client, "predictions/AAA", model="B2", as_of=str(DAYS[-12].date())).json()
    assert empty["model"] == "B2" and empty["sentiment"]["status"] == "no_news"


def test_retroactively_available_sentiment_is_replay_only(client, engine, monkeypatch):
    cutoff = closing_time(PRIOR)
    for prefix in ("API_SENTIMENT_COVERAGE_", "API_OPERATIONAL_SENTIMENT_COVERAGE_"):
        monkeypatch.setenv(prefix + "FROM", closing_time(DAYS[0].date()).isoformat())
        monkeypatch.setenv(prefix + "THROUGH", cutoff.isoformat())
    late = (cutoff + timedelta(seconds=1)).astimezone(UTC)
    with Session(engine) as db:
        db.get(NewsArticle, 1).retrieved_at = late
        db.add(SentimentFeature(news_id=2, positive_score=0.1, neutral_score=0.2, negative_score=0.7,
                                sentiment_label="negative", text_variant="headline_lead", model_name=MODEL_NAME,
                                processed_at=late))
        db.commit()
    operational = get(client, "predictions/AAA", model="B2").json()
    assert operational["model"] == "E0" and operational["prediction_mode"] == "operational"
    assert operational["sentiment"]["operationally_unavailable_articles"] == 2
    assert "unavailable at the prediction cutoff" in operational["fallback_reason"]
    replay = get(client, "predictions/AAA", model="B2", as_of=str(PRIOR)).json()
    assert replay["model"] == "B2" and replay["prediction_mode"] == "historical_replay"


def test_database_failure_and_cors(client, monkeypatch):
    def broken():
        raise OperationalError("private query", {}, Exception("secret"))
    api.app.dependency_overrides[api.open_session] = broken
    monkeypatch.setattr(api, "session_scope", broken)
    response = get(client, "stocks")
    assert response.status_code == 503 and "secret" not in response.text and "private" not in response.text
    response = get(client, "health")
    assert response.status_code == 503 and response.json()["database_available"] is False
    assert response.json()["freshness"] is None
    cors = client.options("/api/v1/stocks", headers={
        "Origin": "https://marketsense-fyp.vercel.app", "Access-Control-Request-Method": "GET"})
    assert cors.status_code == 200


def test_verified_temporary_symbols_are_outside_operational_universe(client, engine):
    with Session(engine) as db:
        db.add(Stock(stock_id=4, symbol="LUCKXD", status="active"))
        db.flush()
        db.add(PriceHistory(stock_id=4, trading_date=FINAL, close=20, created_at=closing_time(FINAL)))
        db.commit()
    assert [row["symbol"] for row in get(client, "stocks").json()] == ["AAA"]
    assert get(client, "overview").json()["latest_market_session"] == str(PRIOR)
    assert get(client, "predictions/LUCKXD").status_code == 404
    assert get(client, "stocks/LUCKXD").status_code == 404
    with Session(engine) as db:
        assert db.get(Stock, 4).symbol == "LUCKXD"
