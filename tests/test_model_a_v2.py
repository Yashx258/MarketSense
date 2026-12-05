import numpy as np
import pandas as pd

from marketsense.features import model_a
from marketsense.features.model_a_v2 import (
    FEATURES, SUSPECT_COL, TARGET_COL, Eligibility, build_dataset, evaluate_predictions,
    split_dataset, trailing_eligibility,
)
from marketsense.features.technical import macd, rsi_wilder
from scripts.build_model_a_dataset import drop_possible_intraday_rows


def price_history():
    dates = pd.bdate_range("2024-01-01", periods=100)
    close = 100 + np.arange(100, dtype=float)
    close[47:] += 40
    return pd.DataFrame({
        "stock_id": 1, "symbol": "AAA", "trading_date": dates,
        "open": close, "high": close, "low": close, "close": close, "volume": 100,
        "rsi": -999, "macd": -999,
    })


def test_trailing_eligibility_requires_history_and_recovers_after_gaps():
    observed = pd.Series([True, True, False, True, False, True, True, True])
    eligible = trailing_eligibility(observed, Eligibility(4, 2, 0.75))
    assert eligible.tolist() == [False, True, False, True, False, False, True, True]


def test_calendar_and_eligibility_are_stable_when_future_coverage_changes():
    prices = price_history()
    thin_date = prices.trading_date.iloc[43]
    others = pd.concat([
        prices.loc[prices.trading_date.ne(thin_date)].assign(stock_id=i, symbol=f"S{i}")
        for i in range(2, 8)
    ])
    prefix, _ = build_dataset(prices.iloc[:60])
    others = others.loc[others.trading_date.gt(prices.trading_date.iloc[40])]
    # Make AAA's later coverage poor while keeping earlier label endpoints intact.
    full, _ = build_dataset(pd.concat([prices.iloc[:60], others], ignore_index=True))
    historical = full.loc[full.symbol.eq("AAA") & full.trading_date.le(prefix.trading_date.max())]
    pd.testing.assert_frame_equal(prefix, historical.reset_index(drop=True))
    assert thin_date in set(historical.trading_date)


def test_flag_threshold_only_changes_diagnostics_and_sensitivity():
    full, counts = build_dataset(price_history())
    no_flags, _ = build_dataset(price_history(), max_daily_move=1)
    pd.testing.assert_frame_equal(full.drop(columns=SUSPECT_COL), no_flags.drop(columns=SUSPECT_COL))
    assert (full["rsi"] == 100).all()
    assert counts["suspect_rows"] == 5 and not no_flags[SUSPECT_COL].any()

    splits = split_dataset(full, full.trading_date.iloc[12], full.trading_date.iloc[24])
    assert splits["train"].label_end_date.max() < splits["validation"].trading_date.min()
    assert splits["validation"].label_end_date.max() < splits["test"].trading_date.min()
    scored = full.assign(score=full[TARGET_COL])
    report = evaluate_predictions(scored, "score", sensitivity=True)
    assert report["primary"]["rows"] == len(full)
    assert report["corporate_action_sensitivity"]["rows"] == len(full) - 5
    assert not set(FEATURES) & {SUSPECT_COL, TARGET_COL}


def test_missing_stock_endpoint_is_not_shifted_to_its_next_observation():
    prices = price_history()
    other = prices.assign(stock_id=2, symbol="BBB")
    prices.loc[55, "close"] = 0
    other.loc[55, "volume"] = np.nan
    dataset, _ = build_dataset(pd.concat([prices, other], ignore_index=True))
    date = prices.trading_date.iloc[50]
    on_date = dataset.loc[dataset.trading_date.eq(date)]
    assert on_date.symbol.tolist() == ["BBB"]


def test_indicators_match_clean_history_and_original_still_uses_supplied_columns():
    raw = price_history()
    raw["created_at"] = raw.trading_date.dt.tz_localize("UTC") + pd.Timedelta(hours=13)
    raw.loc[25, "created_at"] -= pd.Timedelta(hours=2)
    raw.loc[25, "close"] = 10_000
    raw["macd_signal"] = -999
    raw["macd_histogram"] = -999

    clean, dropped = drop_possible_intraday_rows(raw, "17:00")
    assert dropped == 1
    result, _ = build_dataset(clean)
    history = clean.set_index("trading_date")["close"]
    expected = macd(history).rename(columns={"macd_histogram": "macd_hist"})
    expected = expected.div(history, axis=0).add_suffix("_pct")
    expected["rsi"] = rsi_wilder(history)
    assert not np.isclose(macd(raw.set_index("trading_date")["close"]).loc[result.trading_date, "macd"],
                          expected.loc[result.trading_date, "macd_pct"] * history.loc[result.trading_date]).all()
    actual = result.set_index("trading_date")[expected.columns]
    pd.testing.assert_frame_equal(actual, expected.loc[actual.index])

    original, _ = model_a.build_dataset(clean)
    assert list(original.columns) == model_a.NON_FEATURE_COLS + model_a.FEATURES
    assert original["rsi"].eq(-999).all()
