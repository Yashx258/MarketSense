import os
from contextlib import nullcontext
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from marketsense.collectors.base import NewsFetchBlocked
from marketsense.collectors.news_collector import DawnBusinessCollector
from marketsense.collectors.psx_collector import PSXCollector
from marketsense.db.models import Base, NewsArticle, PriceHistory, SentimentFeature, Stock
from marketsense.db import connection
from scripts import refresh_data
from scripts.pending_finbert import METADATA, checksum, export_pending, export_pending_batch, import_pending
from scripts.refresh_data import collect_feed, news_coverage, price_coverage, price_plan

UTC = timezone.utc


@pytest.fixture
def db():
    engine = create_engine(os.getenv('TEST_DATABASE_URL', 'sqlite://'))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_incremental_plan_and_price_insert_are_per_stock_and_idempotent(db):
    db.add_all([Stock(stock_id=1, symbol="AAA"), Stock(stock_id=2, symbol="BBB")])
    db.flush()
    created = datetime(2025, 2, 1, tzinfo=UTC)
    days = [date(2025, 1, day) for day in (1, 2, 3, 6)]
    for stock_id, trading in [(1, days[0]), (1, days[2]), (2, days[0]), (2, days[1])]:
        db.add(PriceHistory(stock_id=stock_id, trading_date=trading, close=10, created_at=created))
    db.add(PriceHistory(stock_id=1, trading_date=days[3], close=999,
                        created_at=datetime(2025, 1, 6, 11, tzinfo=UTC)))
    db.commit()
    before = price_coverage(db, days[-1], 30)
    assert before["stocks"]["AAA"]["latest_session"] == days[2]
    assert before["stocks"]["AAA"]["screened_stored_rows"] == [days[3]]
    assert before["stocks"]["BBB"]["missing_observed_sessions"] == [days[2]]
    plan = price_plan(before, set(), days[0])
    assert plan == {"AAA": str(days[1]), "BBB": str(days[2])}

    class FakePSX:
        def stocks(self, symbol, *, start, end, cache):
            assert start == plan[symbol] and end == str(days[-1]) and not cache
            return pd.DataFrame([
                (start, 10, 12, 9, 11, 100),
                (str(days[-1]), 10, 12, 9, 11, 100),
                ("2025-01-07", 10, 12, 9, 11, 100),
                ("2025-01-05", 20, 12, 9, 11, 100),
            ], columns=["date", "open", "high", "low", "close", "volume"])

    collector = PSXCollector(db, psx=FakePSX())
    first = collector.collect_prices(start_by_symbol=plan, end=str(days[-1]))
    second = collector.collect_prices(start_by_symbol=plan, end=str(days[-1]))
    assert first.succeeded == {"AAA": 1, "BBB": 2}
    assert second.succeeded == {"AAA": 0, "BBB": 0}
    assert first.rejected_rows["AAA"] == {"after_completed_cutoff": 1, "outside_daily_range": 1}
    assert db.scalar(select(PriceHistory.close).where(PriceHistory.stock_id == 1, PriceHistory.trading_date == days[-1])) == 999


def test_pending_export_import_only_changes_missing_scores(db, tmp_path):
    included = NewsArticle(news_id=1, headline="Listed company results", article_text="Lead.\nSecond line.",
                           source="fixture", relevance_status="include")
    db.add_all([included, NewsArticle(news_id=2, headline="Other", source="fixture", relevance_status="reject")])
    db.commit()
    original_path = tmp_path / "pending.parquet"
    assert export_pending(db, original_path) == 1
    duplicate_path = tmp_path / 'duplicate.parquet'
    assert export_pending_batch(db, duplicate_path, previous=original_path) == (1, original_path)
    assert not duplicate_path.exists()
    original = pd.read_parquet(original_path)
    assert original.news_id.tolist() == [1]
    assert original.text_headline_lead.tolist() == ["Listed company results Lead."]
    digest = checksum(original_path)
    scored_at = datetime(2025, 1, 1, tzinfo=UTC)
    scored = original.assign(**METADATA, input_sha256=digest, scored_at_utc=scored_at)
    for prefix in ("hl", "hl_lead"):
        for suffix, value in (("pos", 0.7), ("neu", 0.1), ("neg", 0.2), ("net_sentiment", 0.5)):
            scored[f"{prefix}_{suffix}"] = value

    with pytest.raises(ValueError, match="provenance"):
        import_pending(db, original, scored.assign(model_revision="other"), digest)
    with pytest.raises(AssertionError):
        import_pending(db, original, scored.assign(text_headline="Changed text"), digest)
    assert db.scalar(select(func.count()).select_from(SentimentFeature)) == 0
    result = import_pending(db, original, scored, digest)
    assert result['inserted_scores'] == 2
    assert result['scored_at_utc'] == scored_at.isoformat()
    db.commit()
    times = select(SentimentFeature.processed_at).where(SentimentFeature.text_variant == 'headline')
    processed = db.scalar(times)
    assert processed.replace(tzinfo=UTC) > scored_at
    assert import_pending(db, original, scored, digest)['inserted_scores'] == 0
    assert db.scalar(times) == processed
    assert news_coverage(db)["scored_both"] == 1
    assert export_pending(db, tmp_path / "empty.parquet") == 0
    assert not (tmp_path / "empty.parquet").exists()


def test_failed_feed_never_certifies_empty_coverage():
    class BlockedFeed:
        enabled = True

        def __init__(self, settings):
            pass

        def fetch_bytes(self):
            raise NewsFetchBlocked("HTTP 403")

    result = collect_feed("fixture", datetime.now(UTC) - timedelta(days=1), SimpleNamespace(news_enabled=True),
                          collector_factory=BlockedFeed)
    assert result == dict(status="blocked", coverage="unverified", reason="HTTP 403")


def test_updated_and_naive_feed_timestamps_are_not_publications():
    collector = DawnBusinessCollector()
    assert collector._published({"updated": "Thu, 3 Dec 2026 11:00:00 +0500"}) is None
    assert collector._published({"published": "Thu, 3 Dec 2026 11:00:00", "published_parsed": (2026, 12, 3, 11, 0, 0)}) is None


def test_independent_operations_and_partial_failure(monkeypatch):
    from psxdata import PSXClient

    calls = []

    def broken_market(*args, **kwargs):
        calls.append("market")
        raise RuntimeError("private diagnostic")

    def feed(source, since, settings):
        calls.append(source)
        if source == "broken":
            return dict(status="failed", reason="NetworkError")
        return dict(status="collected")

    monkeypatch.setattr(PSXClient, "__init__", broken_market)
    monkeypatch.setattr(refresh_data, "refresh_lock", lambda _: nullcontext())
    monkeypatch.setattr(refresh_data, "session_scope", lambda: nullcontext())
    monkeypatch.setattr(refresh_data, "price_coverage", lambda *args: dict(stocks={}, latest_session=None))
    monkeypatch.setattr(refresh_data, "price_plan", lambda *args: {})
    monkeypatch.setattr(refresh_data, "missing_technical_symbols", lambda *args: set())
    monkeypatch.setattr(refresh_data, "news_coverage", lambda _: dict(latest_publication=None))
    monkeypatch.setattr(refresh_data, "readiness", lambda *args: {"E0": {}, "B2": {}})
    monkeypatch.setattr(refresh_data, "collect_feed", feed)
    monkeypatch.setattr(refresh_data, "REGISTRY", {key: SimpleNamespace(enabled=True) for key in ("broken", "healthy")})
    args = SimpleNamespace(action="collect", symbols=None, skip_prices=False, skip_news=False,
                           price_lookback=90, news_days=7, readiness_symbol="LUCK")
    start = datetime.now(UTC)
    report = refresh_data.run_refresh(args, start)
    assert calls == ["market", "broken", "healthy"]
    assert report["failures"] == {"price_collection": "RuntimeError", "news_collection": {"broken": "NetworkError"}}
    assert report["news_collection"]["healthy"]["status"] == "collected"

    calls.clear()
    args.action = "market"
    refresh_data.run_refresh(args, start)
    assert calls == ["market"]
    calls.clear()
    args.action = "news"
    refresh_data.run_refresh(args, start)
    assert calls == ["broken", "healthy"]


def test_refresh_lock_serializes_market_and_allows_news(db, monkeypatch):
    if db.bind.dialect.name != "postgresql":
        pytest.skip("PostgreSQL advisory locks")
    monkeypatch.setattr(connection, "get_engine", lambda: db.bind)
    with connection.refresh_lock("market"):
        with pytest.raises(connection.RefreshBusy), connection.refresh_lock("market"):
            pytest.fail("Overlapping market operation acquired the lock")
        with connection.refresh_lock("news"):
            pass
    with connection.refresh_lock("market"):
        pass


def test_feed_retry_keeps_first_retrieval_and_commits_healthy_sources(db, monkeypatch):
    from marketsense.collectors.base import NewsFetchError, NewsItem

    published = datetime(2025, 1, 7, 9, 5, tzinfo=UTC)
    settings = SimpleNamespace(news_enabled=True)
    monkeypatch.setattr(refresh_data, "session_scope", lambda: connection.session_scope(db.bind))

    class Feed:
        enabled = True
        stats = {}
        fails = True

        def __init__(self, settings):
            pass

        def fetch_bytes(self):
            if self.fails:
                raise NewsFetchError("provider detail")
            return b"feed"

        def parse(self, content):
            return [NewsItem(headline="Company results", source=type(self).__name__, published_at=published,
                             url=f"https://example.org/{type(self).__name__}")]

    class Healthy(Feed):
        fails = False

    def collect(factory):
        return collect_feed("fixture", published, settings, collector_factory=factory)

    assert collect(Feed)["status"] == "failed"
    healthy = collect(Healthy)
    assert healthy["stored"]["inserted"] == 1
    assert healthy["coverage"] == "unverified"
    Feed.fails = False
    assert collect(Feed)["stored"]["inserted"] == 1
    assert collect(Healthy)["stored"]["duplicates"] == 1
    article = db.scalar(select(NewsArticle).where(NewsArticle.source == "Healthy"))
    assert refresh_data.utc(article.published_at) == published
    assert refresh_data.utc(article.retrieved_at) == healthy["retrieved_at"]


def test_technical_recovery_after_committed_price_gap(db, monkeypatch):
    from marketsense.db.models import TechnicalFeature

    through = date(2025, 5, 1)
    first = through - timedelta(days=35)
    db.add(Stock(stock_id=1, symbol="AAA"))
    db.flush()
    rows = [PriceHistory(stock_id=1, trading_date=first + timedelta(days=i), close=10 + i)
            for i in range(36)]
    gap = rows.pop(7)
    db.add_all(rows)
    db.commit()
    refresh_data.calculate_and_store(db, ["AAA"], through=through)
    db.add(gap)
    db.commit()

    monkeypatch.setattr(refresh_data, "refresh_lock", lambda _: nullcontext())
    monkeypatch.setattr(refresh_data, "session_scope", lambda: connection.session_scope(db.bind))
    monkeypatch.setattr(refresh_data, "readiness", lambda *args: {"E0": {}, "B2": {}})
    args = SimpleNamespace(action="technical", symbols=None, skip_prices=False, skip_news=False,
                           price_lookback=90, news_days=7, readiness_symbol="LUCK")
    start = datetime(2025, 5, 1, 13, tzinfo=UTC)
    first_run = refresh_data.run_refresh(args, start)
    assert first_run["failures"] == {}
    assert first_run["technical_rows_recomputed"] == {"AAA": 36}
    assert db.scalar(select(func.count()).select_from(TechnicalFeature)) == 36
    assert refresh_data.run_refresh(args, start)["technical_rows_recomputed"] == {}


def test_daily_keeps_going_after_price_and_export_failures(monkeypatch, tmp_path):
    from argparse import Namespace

    calls = []

    def price_coverage(*args):
        calls.append("prices")
        return dict(stocks={}, latest_session=None)

    def bad_plan(*args):
        calls.append("market")
        raise RuntimeError("provider")

    def technical(*args):
        calls.append("technical")
        return set()

    def collect(*args):
        calls.append("news")
        return dict(status="collected")

    def export(*args, **kwargs):
        calls.append("export")
        if calls.count("export") == 1:
            raise OSError("export")
        return 0, None

    def readiness(*args):
        calls.append("readiness")
        return {"E0": {}, "B2": {}}

    monkeypatch.setattr(refresh_data, "refresh_lock", lambda _: nullcontext())
    monkeypatch.setattr(refresh_data, "session_scope", lambda: nullcontext())
    monkeypatch.setattr(refresh_data, "price_coverage", price_coverage)
    monkeypatch.setattr(refresh_data, "price_plan", bad_plan)
    monkeypatch.setattr(refresh_data, "missing_technical_symbols", technical)
    monkeypatch.setattr(refresh_data, "REGISTRY", {"fixture": SimpleNamespace(enabled=True)})
    monkeypatch.setattr(refresh_data, "collect_feed", collect)
    monkeypatch.setattr(refresh_data, "export_pending_batch", export)
    monkeypatch.setattr(refresh_data, "news_coverage", lambda _: dict(latest_publication=None))
    monkeypatch.setattr(refresh_data, "readiness", readiness)
    args = Namespace(action="daily", symbols=None, price_lookback=90, news_days=7,
                     readiness_symbol="LUCK", report=tmp_path / "daily.json")
    start = datetime.now(UTC)
    first = refresh_data.run_daily(args, start)
    assert first["failures"] == {"price_collection": "RuntimeError", "pending_export": "OSError"}
    assert calls == ["prices", "market", "technical", "news", "export", "prices", "readiness"]
    second = refresh_data.run_daily(args, start)
    assert second["pending_export"] == {"pending_exported": 0, "pending_in_batch": 0, "path": None}
    assert not list(tmp_path.iterdir())


def test_daily_lock_failure_still_attempts_read_only_audit(monkeypatch):
    from argparse import Namespace

    def no_database(_):
        raise ConnectionError("private connection information")

    def audit(args, start):
        assert args.action == "audit"
        return {"action": "audit", "failures": {"after": "OperationalError"}}

    monkeypatch.setattr(refresh_data, "refresh_lock", no_database)
    monkeypatch.setattr(refresh_data, "run_refresh", audit)
    result = refresh_data.run_daily(Namespace(action="daily"), datetime.now(UTC))
    assert result == {"action": "daily", "failures": {"after": "OperationalError", "daily": "ConnectionError"}}


def test_price_plan_keeps_cold_start_and_excludes_verified_temporary_symbol():
    day = date(2025, 1, 2)
    row = dict(status="active", latest_session=None, screened_stored_rows=[], missing_observed_sessions=[])
    coverage = dict(stocks={"LUCK": row, "LUCKXD": row}, lookback_start=day, cutoff_date=day)
    assert price_plan(coverage, set(), day) == {"LUCK": day.isoformat()}
    assert price_plan(coverage, {"LUCKXD"}, day) == {}
