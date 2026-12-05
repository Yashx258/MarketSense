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
from scripts.pending_finbert import METADATA, checksum, export_pending, import_pending
from scripts.refresh_data import collect_feed, news_coverage, price_coverage, price_plan

UTC = timezone.utc


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_incremental_plan_and_price_insert_are_per_stock_and_idempotent(db):
    db.add_all([Stock(stock_id=1, symbol="AAA"), Stock(stock_id=2, symbol="BBB")])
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
    original = pd.read_parquet(original_path)
    assert original.news_id.tolist() == [1]
    assert original.text_headline_lead.tolist() == ["Listed company results Lead."]
    digest = checksum(original_path)
    scored = original.assign(**METADATA, input_sha256=digest)
    for prefix in ("hl", "hl_lead"):
        for suffix, value in (("pos", 0.7), ("neu", 0.1), ("neg", 0.2), ("net_sentiment", 0.5)):
            scored[f"{prefix}_{suffix}"] = value

    with pytest.raises(ValueError, match="provenance"):
        import_pending(db, original, scored.assign(model_revision="other"), digest)
    with pytest.raises(AssertionError):
        import_pending(db, original, scored.assign(text_headline="Changed text"), digest)
    assert db.scalar(select(func.count()).select_from(SentimentFeature)) == 0
    assert import_pending(db, original, scored, digest)["inserted_scores"] == 2
    db.commit()
    assert import_pending(db, original, scored, digest)["inserted_scores"] == 0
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
