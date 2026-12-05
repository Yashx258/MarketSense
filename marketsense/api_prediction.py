"""Serve the frozen research models using only trailing feature windows."""
import json
import logging
import os
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy import select
from xgboost.core import XGBoostError

from marketsense.api_data import News, Score, article_symbols, bar_frame, closing_time, score_join, utc
from marketsense.features.model_a import FEATURES, HORIZON, technical_features_for_stock
from marketsense.features.model_a_v2 import Eligibility, clean_price_bars, trailing_eligibility
from marketsense.features.model_b import SCORES, WINDOWS, add_sentiment_features
from marketsense.features.technical import compute_indicators
from marketsense.inference import FrozenDirectionModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = ROOT / "model_b_v2_final_20261203T163824958457Z"
LIMITATIONS = [
    "The up-class probability is uncalibrated and the frozen threshold may differ from 0.5.",
    "The target uses raw closes. Splits, bonus issues and dividends can affect outcomes.",
    "The reserved v2 holdout was previously inspected under the legacy methodology.",
    "B2 is an experimental hybrid. Its paired holdout AUC interval versus E0 includes zero.",
    "Historical predictions replay archived inputs by session and publication time. Archive insertion and scoring times do not establish what was deployed at the historical cutoff.",
]
B2_FEATURES = FEATURES + [
    f"hl_lead_{field}_{width}d"
    for scope, flag in (("market", "has_news"), ("company", "has_company_news"))
    for width in WINDOWS
    for field in [*(f"{scope}_{score}" for score in SCORES), f"{scope}_news_count", flag]
]
log = logging.getLogger(__name__)


def artifact_dir():
    return Path(os.getenv("API_ARTIFACT_DIR", str(DEFAULT_ARTIFACTS)))


@lru_cache(maxsize=4)
def load_model(path, name):
    model = FrozenDirectionModel(path, name)
    expected = FEATURES if name == "E0" else B2_FEATURES
    metadata = model.metadata
    if (model.features != expected or metadata["horizon_sessions"] != HORIZON
            or metadata["feature_transforms"] != "none"
            or metadata["sentiment_required"] is not (name == "B2")
            or not 0 <= metadata["threshold"] <= 1):
        raise ValueError("Frozen model metadata differs from the serving configuration.")
    return model


def available_model(name):
    try:
        return load_model(artifact_dir(), name)
    except (OSError, KeyError, ValueError, TypeError, XGBoostError):
        log.warning("Frozen artifact validation failed for %s", name)
        return None


def sentiment_coverage(*, operational=False):
    bounds = []
    prefix = "API_OPERATIONAL_SENTIMENT_COVERAGE_" if operational else "API_SENTIMENT_COVERAGE_"
    for name in (prefix + "FROM", prefix + "THROUGH"):
        value = os.getenv(name)
        if not value:
            return None, None
        try:
            bound = datetime.fromisoformat(value)
        except ValueError:
            return None, None
        if bound.utcoffset() is None:
            return None, None
        bounds.append(utc(bound))
    return tuple(bounds) if bounds[0] < bounds[1] else (None, None)


def technical_inputs(rows, dates, symbol):
    prices = clean_price_bars(bar_frame(rows).assign(stock_id=rows[0].stock_id, symbol=symbol))
    prices = prices.reset_index(drop=True).join(compute_indicators(prices).drop(columns="trading_date"))
    observed = prices.set_index("trading_date")["close"].reindex(dates[dates >= prices.trading_date.min()]).notna()
    if not trailing_eligibility(observed, Eligibility()).iloc[-1]:
        raise HTTPException(404, "Insufficient trailing price coverage for prediction.")
    features = technical_features_for_stock(prices.set_index("trading_date"), dates).iloc[-1][FEATURES]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise HTTPException(404, "Insufficient complete OHLCV or indicator history for prediction.")
    return features.to_dict()


def hybrid_inputs(session, symbol, dates, *, operational=False):
    lower, upper = (utc(closing_time(day.date())) for day in (dates[-6], dates[-1]))
    coverage_from, coverage_through = sentiment_coverage(operational=operational)
    # Match the archived export cohort. Only exact publication timestamps can
    # establish availability at an intraday cutoff.
    query = (select(News, Score).outerjoin(Score, score_join("headline_lead"))
             .where(News.relevance_status == "include", News.time_precision == "exact",
                    News.published_at > lower, News.published_at <= upper))
    rows = session.execute(query).all()
    late = 0
    if operational:
        on_time = [(article, score) for article, score in rows
                   if max(utc(article.retrieved_at), utc(article.created_at)) <= upper
                   and (score is None or utc(score.processed_at) <= upper)]
        late = len(rows) - len(on_time)
        rows = on_time
    symbols = article_symbols(session, [article for article, _ in rows])
    unscored = sum(score is None for _, score in rows)
    scored = [utc(article.published_at) for article, score in rows if score is not None]
    availability = dict(
        market_articles=len(rows), company_articles=sum(symbol in symbols[article.news_id] for article, _ in rows),
        unscored_articles=unscored, latest_scored_publication_at=max(scored, default=None),
        coverage_through=coverage_through,
        operationally_unavailable_articles=late if operational else None,
    )
    if unscored:
        return {}, dict(**availability, status="unscored")
    if coverage_through is not None and coverage_through < upper:
        return {}, dict(**availability, status="stale")
    if late or coverage_from is None or coverage_from > lower:
        return {}, dict(**availability, status="unverified")

    articles = pd.DataFrame(
        [(article.news_id, utc(article.published_at), symbols[article.news_id], "headline_lead",
          float(score.positive_score), float(score.negative_score), float(score.neutral_score))
         for article, score in rows],
        columns=["news_id", "published_at", "matched_tickers", "text_variant", "pos", "neg", "neu"],
    )
    base = pd.DataFrame({"symbol": [symbol], "trading_date": [dates[-1]]})
    features, groups = add_sentiment_features(base, articles, dates[-6:])
    if FEATURES + groups["hl_lead"] != B2_FEATURES:
        raise RuntimeError("B2 aggregation schema changed.")
    return features.iloc[0][groups["hl_lead"]].to_dict(), dict(
        **availability, status="ready" if rows else "no_news"
    )


def price_status(day, reference):
    if day is None:
        return "unavailable"
    return "stale" if reference - day > timedelta(days=4) else "current"
