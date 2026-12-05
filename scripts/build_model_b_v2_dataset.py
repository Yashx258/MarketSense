"""Attach previously exported FinBERT scores to the corrected E0 cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from marketsense.features.model_a import FEATURES, HORIZON, NON_FEATURE_COLS
from marketsense.features.model_a_v2 import clean_price_bars, split_dataset
from marketsense.features.model_b import VARIANTS, WINDOWS, add_sentiment_features
from marketsense.sentiment.features import cutoff_for_trading_date
from marketsense.sentiment.processor import MODEL_NAME
from scripts.build_model_a_dataset import drop_possible_intraday_rows
from scripts.build_model_a_v2_dataset import read_snapshot
from scripts.import_finbert_scores import validate_scores

VALIDATION_START = "2024-10-08"
TEST_START = "2025-10-01"
DEFAULT_SNAPSHOT = Path("backup_before_extended_news_20261118T182238593389Z.sql")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_articles(input_path, scored_path):
    original = pd.read_parquet(input_path).sort_values("news_id").reset_index(drop=True)
    scored = pd.read_parquet(scored_path).sort_values("news_id").reset_index(drop=True)
    validate_scores(scored)
    pd.testing.assert_frame_equal(original, scored[original.columns])
    timestamps = pd.to_datetime(scored["published_at_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{timestamps.isna().sum()} scored articles lack usable publication timestamps.")
    articles = []
    for variant, prefix in VARIANTS.items():
        renamed = {f"{prefix}_{score}": score for score in ("pos", "neg", "neu")}
        frame = scored[["news_id", "matched_tickers", *renamed]].rename(columns=renamed)
        # Match the precision used by the original PostgreSQL score import.
        frame[["pos", "neg", "neu"]] = frame[["pos", "neg", "neu"]].astype(float).round(5)
        articles.append(frame.assign(text_variant=variant, published_at=timestamps))
    return pd.concat(articles, ignore_index=True)


def verified_calendar(base, raw, cutoff):
    screened, _ = drop_possible_intraday_rows(raw, cutoff)
    clean = clean_price_bars(screened)
    calendar = pd.DatetimeIndex(clean["trading_date"].unique())
    positions = calendar.get_indexer(base["trading_date"])
    if ((positions < 5).any() or (positions + HORIZON >= len(calendar)).any()
            or not (calendar.take(positions + HORIZON) == base["label_end_date"]).all()):
        raise ValueError("The snapshot's calendar does not reproduce the E0 five-session label endpoints.")
    return calendar


def coverage_statistics(dataset, articles, calendar):
    first = cutoff_for_trading_date(calendar[0].date(), "17:00")
    last = cutoff_for_trading_date(dataset.trading_date.max().date(), "17:00")
    before = articles.published_at.le(first)
    after = articles.published_at.gt(last)
    per_variant = {}
    for variant, prefix in VARIANTS.items():
        group = articles.text_variant.eq(variant)
        daily = dataset.drop_duplicates("trading_date")[f"{prefix}_has_news_1d"]
        per_variant[variant] = {
            "score_rows": int(group.sum()),
            "at_or_before_first_calendar_cutoff": int((group & before).sum()),
            "after_last_prediction_cutoff": int((group & after).sum()),
            "within_prediction_calendar": int((group & ~before & ~after).sum()),
            "prediction_dates_with_market_news_1d": int(daily.sum()),
            "prediction_dates_without_market_news_1d": int(daily.eq(0).sum()),
            "stock_sessions_with_company_news_1d": int(dataset[f"{prefix}_has_company_news_1d"].sum()),
        }
    return per_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--e0", type=Path, default=Path("data/model_a_v2"))
    parser.add_argument("--finbert", type=Path, default=Path("data/finbert"))
    parser.add_argument("--out", type=Path, default=Path("data/model_b_v2"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new Model B v2 export directory.")

    input_path = args.finbert / "finbert_input_8149.parquet"
    scored_path = args.finbert / "finbert_scored_8149.parquet"
    articles = load_articles(input_path, scored_path)
    base_path = args.e0 / "model_a_v2_dataset.parquet"
    e0_meta = json.loads((args.e0 / "model_a_v2_meta.json").read_text(encoding="utf-8"))
    base = pd.read_parquet(base_path)
    if (list(base.columns) != NON_FEATURE_COLS + FEATURES or e0_meta["features"] != FEATURES
            or e0_meta["horizon_observed_sessions"] != HORIZON or e0_meta["intraday_cutoff_pkt"] != "17:00"
            or base.duplicated(["symbol", "trading_date"]).any()):
        raise ValueError("Expected the corrected E0 artifact and its original feature definitions.")
    raw, source = read_snapshot(args.snapshot)
    if source != e0_meta["source"]:
        raise ValueError("Use the same historical price snapshot as E0.")
    calendar = verified_calendar(base, raw, e0_meta["intraday_cutoff_pkt"])
    dataset, groups = add_sentiment_features(base, articles, calendar)
    pd.testing.assert_frame_equal(dataset[base.columns], base)
    coverage = coverage_statistics(dataset, articles, calendar)
    splits = split_dataset(base, VALIDATION_START, TEST_START)

    args.out.mkdir(parents=True)
    output = args.out / "model_b_v2_dataset.parquet"
    dataset.to_parquet(output, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(output, columns=list(base.columns)), base)
    metadata = {
        "dataset_sha256": sha256(output),
        "source": source,
        "e0_sha256": sha256(base_path),
        "finbert_input_sha256": sha256(input_path),
        "finbert_scored_sha256": sha256(scored_path),
        "sentiment_model": MODEL_NAME,
        "sentiment_availability": "Publication timestamps from the archived exact-timestamp score cohort",
        "sentiment_window": "(previous observed session cutoff, current session cutoff], inclusive at 17:00 PKT",
        "score_precision_decimals": 5,
        "sentiment_windows_sessions": list(WINDOWS),
        "sentiment_features": groups,
        "model_features": {"E0": FEATURES, "B1": FEATURES + groups["hl"], "B2": FEATURES + groups["hl_lead"]},
        "columns": list(dataset.columns),
        "rows": len(dataset),
        "stocks": int(dataset.symbol.nunique()),
        "prediction_dates": [str(dataset.trading_date.min().date()), str(dataset.trading_date.max().date())],
        "observed_sessions": len(calendar),
        "horizon_observed_sessions": HORIZON,
        "validation_start": VALIDATION_START,
        "reserved_test_start": TEST_START,
        "split_rows": {name: len(rows) for name, rows in splits.items()},
        "rows_purged": len(dataset) - sum(map(len, splits.values())),
        "corporate_action_filter": False,
        "coverage": coverage,
    }
    (args.out / "model_b_v2_meta.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(dataset), "splits": metadata["split_rows"], "coverage": coverage}, indent=2))


if __name__ == "__main__":
    main()
