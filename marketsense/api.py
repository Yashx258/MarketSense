"""MarketSense read-only FastAPI entry point."""
import json
import logging
import math
import os
from datetime import date, datetime, timedelta, timezone
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from xgboost.core import XGBoostError

from marketsense import api_data as data, api_schemas as schemas
from marketsense.api_prediction import (
    LIMITATIONS, artifact_dir, available_model, hybrid_inputs, price_status,
    sentiment_coverage, technical_inputs,
)
from marketsense.db.connection import session_scope
from marketsense.db.models import NewsArticle as News, SentimentFeature as Score, Stock
from marketsense.features.technical import compute_indicators
from marketsense.sentiment.processor import MODEL_NAME
from marketsense.sentiment.text_hygiene import clean_lead_text

log = logging.getLogger(__name__)
app = FastAPI(title="MarketSense API", version="1.0.0")
PREFIX = "/api/v1"
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,https://marketsense-fyp.vercel.app"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("API_CORS_ORIGINS", DEFAULT_ORIGINS).split(",")
                   if origin.strip()],
    allow_methods=["GET"],
    allow_headers=["Accept"],
)
SYMBOL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._&-]{0,19}$"
SymbolPath = Annotated[str, Path(pattern=SYMBOL_PATTERN)]
SymbolQuery = Annotated[str | None, Query(pattern=SYMBOL_PATTERN)]
MONTHS = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12}


def open_session():
    with session_scope() as session:
        yield session


Database = Annotated[Session, Depends(open_session)]


def now():
    return datetime.now(timezone.utc)


@app.exception_handler(SQLAlchemyError)
@app.exception_handler(RuntimeError)
async def service_error(request: Request, error: Exception):
    log.warning("MarketSense request failed (%s)", type(error).__name__)
    return JSONResponse(status_code=503, content={"detail": "A required service is unavailable."})


def get_stock(session, symbol):
    stock = session.scalar(select(Stock).where(Stock.symbol == symbol.upper(), data.regular_stock()))
    if stock is None:
        raise HTTPException(404, "Unknown stock symbol.")
    return stock


def price_change(first, last):
    if first is None or last is None:
        return {"change": None, "change_percent": None}
    return {"change": last - first, "change_percent": (last / first - 1) * 100}


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def news_scope(session, symbol, start, end):
    if start and end and start > end:
        raise HTTPException(422, "start_date must be on or before end_date.")
    return data.news_filters(session, get_stock(session, symbol) if symbol else None, start, end)


@app.get(PREFIX + "/health", response_model=schemas.Health, responses={503: {"model": schemas.Health}})
def health(response: Response):
    models = {name: available_model(name) is not None for name in ("E0", "B2")}
    freshness = None
    try:
        with session_scope() as session:
            instant = now()
            through = data.completed_through(instant)
            dates = data.calendar(session, through, limit=6)
            latest_price = dates[-1] if dates else None
            latest_news, latest_scored, processed = data.latest_news(session, instant.astimezone(data.PKT).date())
            start, end = sentiment_coverage(operational=True)
            status = "unverified"
            if end is not None and latest_price is not None:
                if end < data.closing_time(latest_price):
                    status = "stale"
                elif len(dates) == 6:
                    _, availability = hybrid_inputs(session, "", pd.DatetimeIndex(dates), operational=True)
                    if availability["status"] in {"ready", "no_news"}:
                        status = "current"
            freshness = dict(
                latest_price_date=latest_price, latest_news_date=latest_news,
                latest_scored_news_date=latest_scored, latest_sentiment_processed_at=processed,
                price_status=price_status(latest_price, through),
                sentiment_coverage_from=start, sentiment_coverage_through=end,
                sentiment_coverage_status=status,
            )
    except (SQLAlchemyError, RuntimeError) as error:
        log.warning("Database health check failed (%s)", type(error).__name__)
    database_available = freshness is not None
    if not database_available or not models["E0"]:
        response.status_code = 503
    return dict(status="ok" if database_available and all(models.values()) else "degraded",
                database_available=database_available, models=models, freshness=freshness)


@app.get(PREFIX + "/overview", response_model=schemas.Overview)
def overview(session: Database):
    through = data.completed_through(now())
    dates = data.calendar(session, through, limit=2)
    return dict(stocks_tracked=session.scalar(select(func.count()).select_from(Stock).where(data.tracked_stock(session, through))),
                latest_market_session=dates[-1] if dates else None,
                market_breadth=data.breadth(session, dates), kse100=schemas.OfficialIndex(),
                news_sentiment=data.summary(session, [], "headline_lead"))


@app.get(PREFIX + "/stocks", response_model=list[schemas.StockInfo])
def stocks(session: Database):
    return session.scalars(select(Stock).where(data.tracked_stock(session, data.completed_through(now())))
                           .order_by(Stock.symbol)).all()


@app.get(PREFIX + "/stocks/{symbol}", response_model=schemas.StockDetail)
def stock_detail(symbol: SymbolPath, session: Database):
    stock = get_stock(session, symbol)
    rows = data.stock_rows(session, stock, data.completed_through(now()), limit=2)
    last = rows[-1] if rows else None
    prior = rows[-2].close if len(rows) == 2 else None
    return dict(**schemas.StockInfo.model_validate(stock).model_dump(),
                latest_close=last.close if last else None, previous_close=prior,
                trading_date=last.trading_date if last else None,
                price_stored_at=data.utc(last.created_at) if last else None,
                metadata_updated_at=data.utc(stock.updated_at), **price_change(prior, last.close if last else None))


@app.get(PREFIX + "/stocks/{symbol}/history", response_model=schemas.History)
def history(symbol: SymbolPath, session: Database, timeframe: schemas.Timeframe = "1M"):
    stock = get_stock(session, symbol)
    rows = data.stock_rows(session, stock, data.completed_through(now()))
    points = []
    previous = latest = None
    if rows:
        start = (pd.Timestamp(rows[-1].trading_date) - pd.DateOffset(months=MONTHS[timeframe])).date()
        indicators = compute_indicators(data.bar_frame(rows))
        for bar, indicator in zip(rows, indicators.itertuples(index=False), strict=True):
            if bar.trading_date >= start:
                points.append(dict(date=bar.trading_date, open=finite(bar.open), high=finite(bar.high),
                                   low=finite(bar.low), close=bar.close, volume=bar.volume,
                                   rsi=finite(indicator.rsi), macd=finite(indicator.macd),
                                   signal=finite(indicator.macd_signal), histogram=finite(indicator.macd_histogram)))
        if len(points) >= 2:
            previous, latest = points[0]["close"], points[-1]["close"]
    return dict(symbol=stock.symbol, timeframe=timeframe, observations=points, **price_change(previous, latest))


@app.get(PREFIX + "/news", response_model=schemas.NewsPage)
def news(session: Database, symbol: SymbolQuery = None,
         sentiment: schemas.Label | None = None, variant: schemas.Variant = "headline_lead",
         start_date: date | None = None, end_date: date | None = None,
         page: Annotated[int, Query(ge=1, le=1_000_000)] = 1,
         page_size: Annotated[int, Query(ge=1, le=100)] = 20):
    filters = news_scope(session, symbol, start_date, end_date)
    if sentiment == "unscored":
        filters.append(Score.sentiment_id.is_(None))
    elif sentiment:
        filters.append(Score.sentiment_label == sentiment)
    query = select(News, Score).outerjoin(Score, data.score_join(variant)).where(*filters)
    total = session.scalar(select(func.count()).select_from(query.subquery()))
    rows = session.execute(query.order_by(data.publication_day(session).desc().nulls_last(),
                                         News.published_at.desc().nulls_last(), News.news_id.desc())
                           .offset((page - 1) * page_size).limit(page_size)).all()
    symbols = data.article_symbols(session, [article for article, _ in rows])
    items = []
    for article, score in rows:
        timestamp = (data.utc(article.published_at)
                     if article.published_at and article.time_precision == "exact" else None)
        day = article.published_date
        if day is None and article.published_at:
            day = data.utc(article.published_at).astimezone(data.PKT).date()
        items.append(dict(article_id=article.news_id, headline=article.headline, source=article.source,
                          published_at=timestamp, published_date=day, time_precision=article.time_precision,
                          symbols=symbols[article.news_id], lead_text=clean_lead_text(article.article_text),
                          url=article.url, sentiment=score))
    return dict(variant=variant, sentiment_model=MODEL_NAME, total=total,
                page=page, page_size=page_size, items=items)


@app.get(PREFIX + "/sentiment/summary", response_model=schemas.SentimentSummary)
def sentiment_summary(session: Database, symbol: SymbolQuery = None, variant: schemas.Variant = "headline_lead",
                      start_date: date | None = None, end_date: date | None = None):
    return data.summary(session, news_scope(session, symbol, start_date, end_date), variant)


@app.get(PREFIX + "/predictions/{symbol}", response_model=schemas.Prediction)
def prediction(symbol: SymbolPath, session: Database, model: schemas.Model = "E0", as_of: date | None = None):
    instant = now()
    if as_of and as_of > instant.astimezone(data.PKT).date():
        raise HTTPException(422, "as_of cannot be in the future.")
    through = data.completed_through(instant)
    if as_of is not None:
        through = min(as_of, through)
    stock = get_stock(session, symbol)
    dates = data.calendar(session, through)
    if not dates:
        raise HTTPException(404, "No completed market session by the requested date.")
    rows = data.stock_rows(session, stock, dates[-1])
    if not rows or rows[-1].trading_date != dates[-1]:
        raise HTTPException(404, "Stock has no completed price on the selected market session.")
    session_dates = pd.DatetimeIndex(dates)
    features = technical_inputs(rows, session_dates, stock.symbol)
    selected = model
    fallback = None
    sentiment = {"status": "not_required"}
    frozen = available_model(model)
    if model == "B2":
        hybrid, sentiment = hybrid_inputs(session, stock.symbol, session_dates, operational=as_of is None)
        if sentiment["status"] not in {"ready", "no_news"} or frozen is None:
            fallback = ("B2 artifact unavailable." if frozen is None else
                        f"B2 sentiment status is {sentiment['status']}.")
            if sentiment["operationally_unavailable_articles"]:
                fallback += " Some articles or scores were unavailable at the prediction cutoff."
            selected, frozen = "E0", available_model("E0")
        else:
            features.update(hybrid)
    if frozen is None:
        raise HTTPException(503, "Prediction model unavailable.")
    cutoff = data.closing_time(dates[-1])
    try:
        result = frozen.predict(stock.symbol, cutoff, features, sentiment_ready=selected == "B2")
    except (XGBoostError, ValueError, RuntimeError) as error:
        log.warning("Prediction failed for %s (%s)", selected, type(error).__name__)
        raise HTTPException(503, "Prediction model could not produce a result.") from None
    return dict(**result, requested_model=model, latest_available_data_timestamp=cutoff,
                generated_at=instant, prediction_mode="operational" if as_of is None else "historical_replay",
                latest_price_stored_at=data.utc(rows[-1].created_at),
                experimental_hybrid=selected == "B2", fallback_reason=fallback,
                classification_threshold=frozen.metadata["threshold"],
                price_status=price_status(dates[-1], through), sentiment=sentiment,
                research_limitations=LIMITATIONS)


@app.get(PREFIX + "/models/evaluation", response_model=schemas.Evaluation)
def evaluation():
    try:
        frozen = json.loads((artifact_dir() / "final_evaluation.json").read_text(encoding="utf-8"))
        if not {"E0", "B1", "B2"} <= frozen["test"].keys() or not frozen["paired"]:
            raise ValueError("Incomplete frozen evaluation.")
        json.dumps(frozen, allow_nan=False)
        report = schemas.FrozenEvaluation.model_validate(frozen)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(503, "Frozen historical evaluation unavailable.") from None
    return dict(frozen_evaluation=report, research_limitations=LIMITATIONS)
