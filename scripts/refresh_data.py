"""Manual, repeatable refresh of the existing PSX and RSS data sources."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException
from sqlalchemy import func, select

from marketsense.api import prediction
from marketsense.api_data import calendar, complete_prices, completed_through, score_join, utc
from marketsense.api_prediction import sentiment_coverage
from marketsense.collectors.base import NewsFetchBlocked, NewsFetchError
from marketsense.collectors.news_collector import REGISTRY
from marketsense.collectors.news_store import store_news
from marketsense.collectors.psx_collector import PSXCollector
from marketsense.config import Settings, setup_logging
from marketsense.db.connection import get_engine, session_scope
from marketsense.db.models import NewsArticle as News, PriceHistory as Price, Stock, TechnicalFeature
from marketsense.db.models import SentimentFeature as Score
from marketsense.features.technical import calculate_and_store
from marketsense.sentiment.features import PKT


def price_coverage(session, through, lookback):
    sessions = calendar(session, through)
    first = through - timedelta(days=lookback - 1)
    recent = [day for day in sessions if day >= first]
    stocks = session.execute(select(Stock.stock_id, Stock.symbol, Stock.status).order_by(Stock.symbol)).all()
    bounds = dict((sid, (earliest, latest)) for sid, earliest, latest in session.execute(
        select(Price.stock_id, func.min(Price.trading_date), func.max(Price.trading_date))
        .where(complete_prices(session, through)).group_by(Price.stock_id)
    ))
    observed = defaultdict(set)
    invalid = defaultdict(list)
    for sid, day in session.execute(select(Price.stock_id, Price.trading_date).where(
        Price.trading_date >= first, complete_prices(session, through)
    )):
        observed[sid].add(day)
    for sid, day in session.execute(select(Price.stock_id, Price.trading_date).where(
        Price.trading_date >= first, Price.trading_date <= through, ~complete_prices(session, through)
    ).order_by(Price.trading_date)):
        invalid[sid].append(day)
    coverage = {}
    for sid, symbol, status in stocks:
        earliest, latest = bounds.get(sid, (None, None))
        missing = [day for day in recent if day not in observed[sid] and (earliest is None or day >= earliest)]
        coverage[symbol] = dict(status=status, latest_session=latest,
                                missing_observed_sessions=missing, screened_stored_rows=invalid[sid])
    return dict(latest_session=sessions[-1] if sessions else None, calendar_dates_in_lookback=recent,
                lookback_start=first, cutoff_date=through, stocks=coverage)


def price_plan(coverage, symbols, config_start):
    result = {}
    for symbol, row in coverage["stocks"].items():
        if (symbols and symbol not in symbols) or (not symbols and row["status"] != "active"):
            continue
        latest = row["latest_session"]
        start = latest + timedelta(days=1) if latest else coverage["lookback_start"]
        screened = set(row["screened_stored_rows"])
        start = min([start, *(day for day in row["missing_observed_sessions"] if day not in screened)])
        start = max(start, config_start)
        if start <= coverage["cutoff_date"]:
            result[symbol] = start.isoformat()
    return result


def missing_technical_symbols(session, through, symbols):
    recorded = select(TechnicalFeature.technical_id).where(
        TechnicalFeature.stock_id == Price.stock_id, TechnicalFeature.trading_date == Price.trading_date
    ).exists()
    return set(session.scalars(select(Stock.symbol).join(Price, Price.stock_id == Stock.stock_id)
                               .where(Stock.symbol.in_(symbols), complete_prices(session, through))
                               .group_by(Stock.symbol).having(func.count() >= 34, func.count().filter(~recorded) > 0)))


def news_coverage(session):
    sources = {}
    for source, published, retrieved, count in session.execute(
        select(News.source, func.max(News.published_at), func.max(News.retrieved_at), func.count()).group_by(News.source)
    ):
        sources[source] = dict(latest_publication=published, latest_retrieval=retrieved, stored=count)
    total = session.scalar(select(func.count()).select_from(News).where(News.relevance_status == "include"))
    pending = {}
    scored_dates = {}
    for variant in ("headline", "headline_lead"):
        join = score_join(variant)
        pending[variant] = session.scalar(
            select(func.count()).select_from(News).outerjoin(Score, join)
            .where(News.relevance_status == "include", Score.news_id.is_(None))
        )
        scored_dates[variant] = session.scalar(select(func.max(News.published_at)).select_from(News).join(Score, join))
    scored_both = session.scalar(select(func.count()).select_from(News).where(
        News.relevance_status == "include",
        *(select(Score.news_id).where(score_join(variant)).correlate(News).exists()
          for variant in ("headline", "headline_lead")),
    ))
    return dict(sources=sources, latest_publication=max((row["latest_publication"] for row in sources.values()
                                                       if row["latest_publication"]), default=None),
                latest_scored_publication=scored_dates, eligible=total, scored_both=scored_both,
                pending_articles=total - scored_both, pending_by_variant=pending)


def collect_feed(source, since, settings, *, collector_factory=None):
    factory = collector_factory or REGISTRY[source]
    if not factory.enabled:
        return dict(status="disabled", coverage="unverified", reason="No verified enabled feed.")
    if not settings.news_enabled:
        return dict(status="disabled", coverage="unverified", reason="NEWS_COLLECTION_ENABLED is not true.")
    collector = factory(settings=settings)
    try:
        content = collector.fetch_bytes()
        received = datetime.now(timezone.utc)
        items = collector.parse(content)
        available = [utc(item.published_at) for item in items if item.published_at]
        items = [item for item in items if item.published_at is None or utc(item.published_at) >= since]
        with session_scope() as session:
            report = store_news(session, items, retrieved_at=received)
        return dict(status="collected", coverage="unverified", requested_since=since,
                    oldest_feed_publication=min(available, default=None), newest_feed_publication=max(available, default=None),
                    retrieved_at=received, parser=collector.stats, stored=asdict(report))
    except NewsFetchBlocked as exc:
        return dict(status="blocked", coverage="unverified", reason=str(exc))
    except NewsFetchError as exc:
        return dict(status="failed", coverage="unverified", reason=str(exc))
    except Exception as exc:
        return dict(status="failed", coverage="unverified", reason=type(exc).__name__)


def readiness(session, symbol):
    result = {}
    for model in ("E0", "B2"):
        try:
            output = prediction(symbol, session, model=model)
            result[model] = {key: output[key] for key in (
                "model", "prediction_timestamp", "generated_at", "price_status", "sentiment", "fallback_reason",
                "predicted_direction", "probability_up", "classification_threshold",
            )}
        except HTTPException as exc:
            result[model] = dict(status=exc.status_code, reason=exc.detail)
    return result


def backup_database(output, pg_bin=None):
    url = get_engine().url
    if url.get_backend_name() != "postgresql":
        raise ValueError("Backup requires PostgreSQL.")
    output.parent.mkdir(parents=True, exist_ok=True)
    client = Path(pg_bin) if pg_bin else Path()
    env = {**os.environ, "PGPASSWORD": url.password or ""}
    with TemporaryDirectory(dir=output.parent) as temp:
        archive = Path(temp) / "backup.dump"
        command = [str(client / "pg_dump"), "--no-password", "--format=custom", "--file", str(archive)]
        for flag, value in (("--host", url.host), ("--port", url.port), ("--username", url.username),
                            ("--dbname", url.database)):
            if value is not None:
                command.extend((flag, str(value)))
        subprocess.run(command, env=env, check=True)
        subprocess.run([str(client / "pg_restore"), "--list", str(archive)], stdout=subprocess.DEVNULL, check=True)
        # Hard-link the verified file without replacing an existing backup.
        os.link(archive, output)
    return output.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "collect", "backup"])
    parser.add_argument("--skip-prices", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument("--symbols", nargs="+", help="Limit PSX refresh to these stored symbols.")
    parser.add_argument("--price-lookback", type=int, default=90)
    parser.add_argument("--news-days", type=int, default=7)
    parser.add_argument("--readiness-symbol", default="LUCK")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path, help="New custom-format file for the backup action.")
    parser.add_argument("--pg-bin", type=Path, help="Directory containing pg_dump and pg_restore.")
    args = parser.parse_args()
    if args.action == "backup":
        if args.output is None or args.output.exists():
            parser.error("Use --output with a new backup filename.")
        print(f"Verified PostgreSQL backup: {args.output} ({backup_database(args.output, args.pg_bin)} bytes)")
        return 0
    if min(args.price_lookback, args.news_days) < 1:
        parser.error("Lookback windows must be positive.")
    if args.report and args.report.exists():
        parser.error("Use a new report filename.")
    setup_logging()
    start = datetime.now(timezone.utc)
    through = completed_through(start)
    settings = Settings()
    with session_scope() as session:
        before = dict(prices=price_coverage(session, through, args.price_lookback), news=news_coverage(session))
    report = dict(started_at=start, before=before)
    failed = False
    if args.action == "collect":
        if not args.skip_prices:
            requested = {symbol.upper() for symbol in args.symbols or []}
            if unknown := requested - before["prices"]["stocks"].keys():
                parser.error(f"Unknown symbols: {', '.join(sorted(unknown))}")
            plan = price_plan(before["prices"], requested, date.fromisoformat(settings.price_start_date))
            from psxdata import PSXClient
            client = PSXClient(cache_dir=str(Path("data/refresh/psx-cache").resolve()))
            with session_scope() as session:
                collected = PSXCollector(session, settings, psx=client).collect_prices(
                    end=through.isoformat(), start_by_symbol=plan)
            report["price_collection"] = dict(plan=plan, **asdict(collected))
            failed |= bool(collected.failed or collected.skipped or collected.no_data or collected.rejected_rows)
            try:
                scope = requested or {symbol for symbol, row in before["prices"]["stocks"].items()
                                      if row["status"] == "active"}
                with session_scope() as session:
                    changed = {symbol for symbol, count in collected.succeeded.items() if count}
                    targets = changed | missing_technical_symbols(session, through, scope)
                    if targets:
                        report["technical_rows_recomputed"] = calculate_and_store(session, sorted(targets), through=through)
            except Exception as exc:
                report["technical_error"] = type(exc).__name__
                failed = True
        if not args.skip_news:
            report["news_collection"] = {
                source: collect_feed(source, start - timedelta(days=args.news_days), settings)
                for source in REGISTRY
            }
            failed |= any(row["status"] != "collected" for row in report["news_collection"].values())
    with session_scope() as session:
        report["after"] = (dict(prices=price_coverage(session, through, args.price_lookback), news=news_coverage(session))
                           if args.action == "collect" else before)
        report["operational_readiness"] = readiness(session, args.readiness_symbol.upper())
        report["manual_coverage_bounds"] = sentiment_coverage(operational=True)
        report["historical_replay_bounds"] = sentiment_coverage()
    payload = json.dumps(report, indent=2, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as output:
            output.write(payload + "\n")
    print(payload if not args.report else f"Refresh report: {args.report} (partial={failed})")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
