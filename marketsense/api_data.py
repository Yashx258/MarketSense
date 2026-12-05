"""Read-only price and news queries for the API."""
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import pandas as pd
from sqlalchemy import Date, Numeric, Time, and_, case, cast, func, or_, select
from sqlalchemy.orm import aliased

from marketsense.db.models import NewsArticle as News, NewsArticleStock as Link
from marketsense.db.models import PriceHistory as Price, SentimentFeature as Score, Stock
from marketsense.sentiment.features import PKT
from marketsense.sentiment.processor import MODEL_NAME
from marketsense.stock_universe import EXCLUDED_OPERATIONAL_SYMBOLS

CUTOFF = time(17)
OHLCV = ["open", "high", "low", "close", "volume"]


def utc(value):
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def closing_time(day):
    return datetime.combine(day, CUTOFF, PKT)


def completed_through(now):
    local = now.astimezone(PKT)
    return local.date() - timedelta(days=local.time() < CUTOFF)


def complete_prices(session, through, price=Price):
    if session.bind.dialect.name == "postgresql":
        local = func.timezone("Asia/Karachi", price.created_at)
        local_date = cast(local, Date)
        local_time = cast(local, Time)
        cutoff = CUTOFF
        infinity = cast("Infinity", Numeric)
    else:
        local_date = func.date(price.created_at, "+5 hours")
        local_time = func.time(price.created_at, "+5 hours")
        cutoff = str(CUTOFF)
        infinity = Decimal("Infinity")
    return and_(price.trading_date <= through, price.close > 0, price.close < infinity,
                or_(local_date != price.trading_date, local_time >= cutoff))


def regular_stock():
    return Stock.symbol.not_in(EXCLUDED_OPERATIONAL_SYMBOLS)


def tracked_stock(session, through):
    history = select(Price.stock_id).where(
        Price.stock_id == Stock.stock_id, complete_prices(session, through)
    ).exists()
    return and_(regular_stock(), history)


def calendar(session, through, limit=None):
    query = (select(Price.trading_date).join(Stock, Stock.stock_id == Price.stock_id)
             .where(regular_stock(), complete_prices(session, through))
             .distinct().order_by(Price.trading_date.desc()).limit(limit))
    return list(reversed(session.scalars(query).all()))


def stock_rows(session, stock, through, limit=None):
    query = (select(Price).where(Price.stock_id == stock.stock_id, complete_prices(session, through))
             .order_by(Price.trading_date.desc()).limit(limit))
    return list(reversed(session.scalars(query).all()))


def bar_frame(rows):
    return pd.DataFrame(
        [(row.trading_date, *(getattr(row, field) for field in OHLCV)) for row in rows],
        columns=["trading_date", *OHLCV],
    )


def breadth(session, dates):
    result = dict(advancing=0, declining=0, unchanged=0, without_comparison=0,
                  comparison_session=dates[-2] if len(dates) == 2 else None)
    if not dates:
        return result
    previous = aliased(Price)
    query = (select(Price.close, previous.close).join(Stock, Stock.stock_id == Price.stock_id)
             .where(regular_stock(), Price.trading_date == dates[-1],
             complete_prices(session, dates[-1])).outerjoin(previous, and_(
                 previous.stock_id == Price.stock_id, previous.trading_date == result["comparison_session"],
                 complete_prices(session, dates[-1], previous),
             )))
    for close, prior in session.execute(query):
        if prior is None:
            result["without_comparison"] += 1
        else:
            result["advancing" if close > prior else "declining" if close < prior else "unchanged"] += 1
    return result


def score_join(variant):
    return and_(Score.news_id == News.news_id, Score.model_name == MODEL_NAME, Score.text_variant == variant)


def publication_day(session):
    if session.bind.dialect.name == "postgresql":
        return func.coalesce(News.published_date, cast(func.timezone("Asia/Karachi", News.published_at), Date))
    return func.coalesce(News.published_date, func.date(News.published_at, "+5 hours"))


def news_filters(session, stock, start, end):
    filters = []
    if stock is not None:
        filters.append(or_(News.stock_id == stock.stock_id, select(Link.news_id).where(
            Link.news_id == News.news_id, Link.stock_id == stock.stock_id).exists()))
    day = publication_day(session)
    if start:
        filters.append(day >= start)
    if end:
        filters.append(day <= end)
    return filters


def summary(session, filters, variant):
    exact_time = case((News.time_precision == "exact", News.published_at))
    rows = session.execute(select(Score.sentiment_label, func.count(News.news_id), func.max(exact_time))
                           .select_from(News).outerjoin(Score, score_join(variant))
                           .where(*filters).group_by(Score.sentiment_label))
    counts = dict(positive=0, negative=0, neutral=0, unscored=0)
    latest = None
    for label, count, timestamp in rows:
        counts[label or "unscored"] = count
        if label and timestamp:
            latest = max(filter(None, (latest, utc(timestamp))))
    return dict(**counts, latest_scored_publication_at=latest, variant=variant, sentiment_model=MODEL_NAME)


def article_symbols(session, articles):
    ids = [article.news_id for article in articles]
    linked = (select(Link.news_id, Stock.symbol).join(Stock, Stock.stock_id == Link.stock_id)
              .where(Link.news_id.in_(ids)))
    direct = (select(News.news_id, Stock.symbol).join(Stock, Stock.stock_id == News.stock_id)
              .where(News.news_id.in_(ids)))
    symbols = defaultdict(list)
    for news_id, symbol in session.execute(linked.union(direct).order_by(Stock.symbol)):
        symbols[news_id].append(symbol)
    return symbols


def latest_news(session, through: date):
    day = publication_day(session)
    newest = session.scalar(select(func.max(day)).where(day <= through))
    scored_day, processed = session.execute(
        select(func.max(day), func.max(Score.processed_at)).select_from(News)
        .join(Score, score_join("headline_lead")).where(day <= through)
    ).one()
    return newest, scored_day, utc(processed) if processed else None
