"""Export Model A v2 from PostgreSQL or a local plain-format pg_dump snapshot."""
import argparse
import hashlib
import json
import re
from dataclasses import asdict
from datetime import time
from io import StringIO
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from marketsense.db.connection import get_engine
from marketsense.features.market_context import CONTEXT_FEATURES
from marketsense.features.model_a_v2 import FEATURES, HORIZON, Eligibility, build_dataset
from scripts.build_model_a_dataset import drop_possible_intraday_rows

QUERY = text("""
    SELECT p.stock_id, s.symbol, p.trading_date, p.open, p.high, p.low, p.close,
           p.volume, p.created_at
    FROM price_history p JOIN stocks s ON p.stock_id = s.stock_id
""")


def read_snapshot(path):
    """Read the stock and raw price COPY blocks without executing dump SQL."""
    copy_header = re.compile(r"COPY public\.(price_history|stocks) \(([^)]+)\) FROM stdin;\n")
    tables = {}
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for raw_line in stream:
            fingerprint.update(raw_line)
            match = copy_header.fullmatch(raw_line.decode("utf-8").replace("\r\n", "\n"))
            if match is None:
                continue
            table, columns = match.groups()
            if table in tables:
                raise ValueError(f"Duplicate COPY block for {table}.")
            rows = StringIO()
            for raw_row in stream:
                fingerprint.update(raw_row)
                if raw_row.rstrip(b"\r\n") == b"\\.":
                    break
                rows.write(raw_row.decode("utf-8"))
            else:
                raise ValueError(f"Unterminated COPY block for {table}.")
            rows.seek(0)
            tables[table] = pd.read_csv(rows, sep="\t", names=columns.split(", "), na_values=[r"\N"],
                                        keep_default_na=False, quoting=3)
    if tables.keys() != {"price_history", "stocks"}:
        raise ValueError("Expected public.price_history and public.stocks COPY blocks.")
    raw = tables["price_history"].merge(tables["stocks"][["stock_id", "symbol"]],
                                       on="stock_id", how="left", validate="many_to_one")
    if raw["symbol"].isna().any():
        raise ValueError("Every price row must have a matching stock.")
    raw["trading_date"] = pd.to_datetime(raw["trading_date"])
    return raw, {"backup": path.name, "sha256": fingerprint.hexdigest()}


def export_dataset(raw, out, policy, cutoff, max_daily_move, *, source, market_context=False, clip_proxy=False):
    parquet = out / "model_a_v2_dataset.parquet"
    manifest = out / "model_a_v2_meta.json"
    if parquet.exists() or manifest.exists():
        raise FileExistsError("Choose a new output directory to preserve the previous export.")
    clean, intraday_count = drop_possible_intraday_rows(raw, cutoff)
    dataset, counts = build_dataset(clean, policy, max_daily_move, market_context=market_context, clip_proxy=clip_proxy)
    features = FEATURES + (CONTEXT_FEATURES if market_context else [])
    metadata = {
        "source": source,
        "features": features,
        "horizon_observed_sessions": HORIZON,
        "eligibility": asdict(policy),
        "calendar": "Distinct dates with at least one valid close after intraday screening",
        "intraday_cutoff_pkt": cutoff,
        "max_daily_move_flag": max_daily_move,
        "corporate_action_flag_policy": "diagnostic only",
        "price_basis": "raw close",
        "prediction_dates": [str(dataset.trading_date.min().date()), str(dataset.trading_date.max().date())],
        "latest_label_end_date": str(dataset.label_end_date.max().date()),
        "missing_values_by_feature": dataset[features].isna().sum().to_dict(),
        "counts": {
            "price_rows_read": len(raw),
            "intraday_bars_dropped": intraday_count,
            "stocks_in_dataset": dataset.symbol.nunique(),
            **counts,
        },
    }
    if market_context:
        metadata["market_context_features"] = CONTEXT_FEATURES
        statistics = dataset[CONTEXT_FEATURES].describe(percentiles=[0.01, 0.5, 0.99])
        metadata["market_context_distribution"] = statistics.astype(object).where(statistics.notna(), None).to_dict()
    out.mkdir(parents=True, exist_ok=True)
    with parquet.open("xb") as stream:
        dataset.to_parquet(stream, index=False)
    with manifest.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(dataset):,} rows to {out}")


def main():
    defaults = Eligibility()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path, help="plain-format PostgreSQL dump")
    parser.add_argument("--market-context", action="store_true")
    parser.add_argument("--clip-proxy", action="store_true", help="clip eligible constituent returns at ±10%")
    parser.add_argument("--coverage-window", type=int, default=defaults.window_sessions)
    parser.add_argument("--min-observations", type=int, default=defaults.min_observations)
    parser.add_argument("--min-coverage", type=float, default=defaults.min_coverage)
    parser.add_argument("--max-daily-move", type=float, default=0.10)
    parser.add_argument("--intraday-cutoff", type=time.fromisoformat, default="17:00")
    args = parser.parse_args()
    if args.clip_proxy and not args.market_context:
        parser.error("--clip-proxy requires --market-context.")
    if args.intraday_cutoff.tzinfo or args.intraday_cutoff.second or args.intraday_cutoff.microsecond:
        parser.error("Expected a local PKT time at minute precision for --intraday-cutoff.")
    policy = Eligibility(args.coverage_window, args.min_observations, args.min_coverage)
    cutoff = args.intraday_cutoff.isoformat(timespec="minutes")

    default_out = "data/model_a_v2_market_context" if args.market_context else "data/model_a_v2"
    out = args.out or Path(f"{default_out}_clipped" if args.clip_proxy else default_out)
    if args.snapshot:
        raw, source = read_snapshot(args.snapshot)
    else:
        with get_engine().connect() as connection:
            connection.execute(text("SET TRANSACTION READ ONLY"))
            raw = pd.read_sql(QUERY, connection)
        source = "PostgreSQL price_history and stocks"
    export_dataset(raw, out, policy, cutoff, args.max_daily_move, source=source,
                   market_context=args.market_context, clip_proxy=args.clip_proxy)


if __name__ == "__main__":
    main()
