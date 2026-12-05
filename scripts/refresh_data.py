"""Unattended or manual refresh of the existing PSX and RSS data sources."""
from __future__ import annotations

import argparse
import json
import os
import logging
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import func, select

from marketsense.api import prediction
from marketsense.api_data import calendar, complete_prices, completed_through, score_join, utc
from marketsense.api_prediction import sentiment_coverage
from marketsense.collectors.base import NewsFetchBlocked, NewsFetchError
from marketsense.collectors.news_collector import REGISTRY
from marketsense.collectors.news_store import store_news
from marketsense.collectors.psx_collector import PSXCollector
from marketsense.config import Settings
from marketsense.db.connection import RefreshBusy, get_engine, refresh_lock, session_scope
from marketsense.db.models import NewsArticle as News, PriceHistory as Price, Stock, TechnicalFeature
from marketsense.db.models import SentimentFeature as Score
from marketsense.features.technical import calculate_and_store
from marketsense.sentiment.features import PKT
from scripts.pending_finbert import export_pending_batch
from marketsense.stock_universe import EXCLUDED_OPERATIONAL_SYMBOLS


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
        if symbol in EXCLUDED_OPERATIONAL_SYMBOLS:
            continue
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
    try:
        collector = factory(settings=settings)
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
        reason = next((code for code in ("HTTP 401", "HTTP 403", "HTTP 429")
                       if str(exc) == code or str(exc).startswith(code + " ")), "robots_or_access_blocked")
        return dict(status="blocked", coverage="unverified", reason=reason)
    except NewsFetchError as exc:
        return dict(status="failed", coverage="unverified", reason=type(exc).__name__)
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


def run_refresh(args, start):
    through = completed_through(start)
    report = dict(action=args.action, started_at=start, cutoff_date=through,
                  failures={}, operations={})
    settings = Settings() if args.action != "audit" else None
    requested = {symbol.upper() for symbol in args.symbols or []}

    def snapshot():
        with session_scope() as session:
            return dict(prices=price_coverage(session, through, args.price_lookback),
                        news=news_coverage(session))

    def record(name, work):
        try:
            report[name] = work()
            report["operations"][name] = "completed"
            return report[name]
        except Exception as exc:
            report["failures"][name] = type(exc).__name__
            report["operations"][name] = "busy" if isinstance(exc, RefreshBusy) else "failed"

    def market():
        with refresh_lock("market"):
            with session_scope() as session:
                prices = price_coverage(session, through, args.price_lookback)
            if requested - prices["stocks"].keys():
                raise ValueError("Unknown stored symbols.")
            if requested & EXCLUDED_OPERATIONAL_SYMBOLS:
                raise ValueError("Requested symbol is outside the operational stock universe.")
            scope = requested or {symbol for symbol, row in prices["stocks"].items()
                                  if row["status"] == "active" and symbol not in EXCLUDED_OPERATIONAL_SYMBOLS}
            def collect_prices():
                plan = price_plan(prices, requested, date.fromisoformat(settings.price_start_date))
                from psxdata import PSXClient
                with session_scope() as session:
                    collected = PSXCollector(
                        session, settings, psx=PSXClient(cache_dir=str(Path("data/refresh/psx-cache").resolve()))
                    ).collect_prices(end=through.isoformat(), start_by_symbol=plan)
                if collected.failed or collected.skipped or collected.no_data or collected.rejected_rows:
                    report["failures"]["price_collection"] = "See per-symbol results."
                return dict(plan=plan, inserted_rows=sum(collected.succeeded.values()), updated_rows=0,
                            rejected_count=sum(sum(reasons.values()) for reasons in collected.rejected_rows.values()),
                            **asdict(collected))

            prices = record("price_collection", collect_prices) if args.action != "technical" else None
            changed = {symbol for symbol, count in prices["succeeded"].items() if count} if prices else set()
            if args.action in {"collect", "technical", "daily"}:
                def technical():
                    with session_scope() as session:
                        targets = requested if args.action == "technical" and requested else (
                            changed | missing_technical_symbols(session, through, scope)
                        )
                        return calculate_and_store(session, sorted(targets), through=through) if targets else {}

                record("technical_rows_recomputed", technical)
        return "partial" if report["failures"].keys() & {"price_collection", "technical_rows_recomputed"} else "ok"

    def news():
        with refresh_lock("news"):
            rows = {
                source: collect_feed(source, start - timedelta(days=args.news_days), settings)
                for source in REGISTRY
            }
        unsuccessful = {source: row["reason"] for source, row in rows.items()
                        if REGISTRY[source].enabled and row["status"] != "collected"}
        if unsuccessful:
            report["failures"]["news_collection"] = unsuccessful
        return rows

    def pending():
        output = args.report.with_suffix(".pending.parquet")
        with refresh_lock("sentiment"), session_scope() as session:
            previous = max((path for path in output.parent.glob("daily_*.pending.parquet") if path != output),
                           default=None)
            count, batch = export_pending_batch(session, output, limit=100, previous=previous)
        return dict(pending_exported=count if batch == output else 0, pending_in_batch=count,
                    path=str(batch) if batch else None)

    if args.action == "collect":
        record("before", snapshot)
    if args.action in {"market", "technical", "daily"} or (args.action == "collect" and not args.skip_prices):
        record("market", market)
    if args.action in {"news", "daily"} or (args.action == "collect" and not args.skip_news):
        record("news_collection", news)
    if args.action == "daily":
        record("pending_export", pending)
    after = record("after", snapshot)
    if after is not None:
        latest = after["prices"]["latest_session"]
        publication = after["news"]["latest_publication"]
        report["freshness"] = dict(latest_completed_market_session=latest,
                                   market_calendar_days_behind=(through - latest).days if latest else None,
                                   latest_news_publication=publication,
                                   news_age_seconds=(datetime.now(timezone.utc) - utc(publication)).total_seconds()
                                   if publication else None)

    def audit_readiness():
        with session_scope() as session:
            return readiness(session, args.readiness_symbol.upper())

    record("operational_readiness", audit_readiness)
    record("manual_coverage_bounds", lambda: sentiment_coverage(operational=True))
    record("historical_replay_bounds", sentiment_coverage)
    return report


def run_daily(args, start):
    try:
        with refresh_lock("daily"):
            return run_refresh(args, start)
    except RefreshBusy:
        return dict(action="daily", started_at=start, operations={"daily": "busy"},
                    failures={"daily": "RefreshBusy"})
    except Exception as exc:
        # Even if lock acquisition or an unexpected setup error prevents the daily run,
        # attempt the read-only audit to record what is available.
        audit_args = argparse.Namespace(**vars(args))
        audit_args.action = "audit"
        report = run_refresh(audit_args, start)
        report["action"] = "daily"
        report["failures"]["daily"] = type(exc).__name__
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "collect", "market", "technical", "news", "backup", "daily"])
    parser.add_argument("--skip-prices", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    parser.add_argument("--symbols", nargs="+", help="Limit price and technical refresh to these stored symbols.")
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
    start = datetime.now(timezone.utc)
    if args.action == "daily" and args.report is None:
        run_id = f"{start:%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}"
        args.report = Path("data/refresh") / f"daily_{run_id}.json"
    if args.report and args.report.exists():
        parser.error("Use a new report filename.")
    # The JSON report contains sanitized failure reasons. Provider exception logs can contain inputs.
    logging.disable(logging.CRITICAL)
    try:
        report = run_daily(args, start) if args.action == "daily" else run_refresh(args, start)
    except Exception as exc:
        report = dict(action=args.action, started_at=start, failures={"refresh": type(exc).__name__})
    report["completed_at"] = datetime.now(timezone.utc)
    report["status"] = "failed" if report["failures"] else "ok"
    payload = json.dumps(report, indent=2, default=str)
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as output:
                output.write(payload + "\n")
        except OSError as exc:
            report["failures"]["report"] = type(exc).__name__
            report["status"] = "failed"
            print(json.dumps(report, default=str))
            return 1
    print(payload if not args.report else json.dumps(dict(status=report["status"], report=str(args.report))))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
