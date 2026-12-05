import numpy as np
import pandas as pd
import pytest

from marketsense.features.market_context import (
    CONTEXT_FEATURES, MARKET_FEATURES, build_market_proxy, relative_features,
)
from marketsense.features.model_a_v2 import FEATURES, SUSPECT_COL, Eligibility, build_dataset, trailing_eligibility


def test_equal_weight_breadth_and_compounding_without_filling_gaps():
    closes = pd.DataFrame({"A": [100, 110, np.nan, 121, 110], "B": [100, 90, 99, 108.9, 108.9]})
    eligible = closes.notna()
    eligible.loc[4, "B"] = False
    proxy = build_market_proxy(closes, eligible)
    np.testing.assert_allclose(proxy.market_ret_1d, [np.nan, 0, 0.1, 0.1, 110 / 121 - 1], atol=1e-14)
    np.testing.assert_allclose(proxy.market_advance_fraction, [np.nan, 0.5, 1, 1, 0])
    assert proxy.return_contributors.tolist() == [0, 2, 1, 1, 1]
    assert proxy.market_ret_3d.iloc[3] == pytest.approx(1.1**2 - 1)
    assert proxy.market_ret_3d.iloc[:3].isna().all()
    assert relative_features(closes["A"], proxy).relative_ret_1d.iloc[3:4].isna().all()


def test_moving_average_breadth_and_proxy_level_features():
    closes = pd.DataFrame({"A": 100 + np.arange(25), "B": 100 - np.arange(25), "C": 100.0})
    closes.loc[18, "C"] = np.nan
    proxy = build_market_proxy(closes, closes.notna())
    assert proxy.market_above_sma20_fraction.iloc[:19].isna().all()
    assert proxy.market_above_sma20_fraction.iloc[19] == 0.5
    assert proxy.sma20_contributors.iloc[19] == 2
    level = (1 + proxy.market_ret_1d.iloc[1:]).cumprod().iloc[-20:]
    assert proxy.market_drawdown_20d.iloc[-1] == pytest.approx(level.iloc[-1] / level.max() - 1)
    assert proxy.market_sma20_ratio.iloc[-1] == pytest.approx(level.iloc[-1] / level.mean() - 1)
    assert proxy.market_vol_10d.iloc[-1] == pytest.approx(proxy.market_ret_1d.iloc[-10:].std())
    assert proxy.market_vol_20d.iloc[-1] == pytest.approx(proxy.market_ret_1d.iloc[-20:].std())


def test_relative_rolling_moments_pair_twenty_consecutive_sessions():
    daily = np.resize([0.01, -0.02, 0.03, -0.01], 30)
    closes = pd.DataFrame({"market": np.r_[1, np.cumprod(1 + daily)]})
    proxy = build_market_proxy(closes, closes.notna())
    stock = pd.Series(np.r_[1, np.cumprod(1 + 2 * daily)])
    relative = relative_features(stock, proxy)
    for width in (1, 3, 5, 10, 20):
        assert relative[f"relative_ret_{width}d"].iloc[-1] == pytest.approx(
            np.prod(1 + 2 * daily[-width:]) - np.prod(1 + daily[-width:])
        )
    assert pd.isna(relative.loc[19, "stock_market_beta_20d"])
    assert relative.loc[20, "stock_market_beta_20d"] == pytest.approx(2)
    assert relative.loc[20, "stock_market_vol_ratio_20d"] == pytest.approx(2)
    assert relative.loc[20, "stock_market_corr_20d"] == pytest.approx(1)
    assert pd.isna(relative_features(stock.drop(index=10), proxy).loc[20, "stock_market_beta_20d"])


def test_no_contributors_break_compounding_and_zero_variance_is_missing():
    closes = pd.DataFrame({"A": np.full(50, 100.0)})
    eligible = closes.notna()
    eligible.loc[22] = False
    proxy = build_market_proxy(closes, eligible)
    assert proxy.return_contributors.loc[22] == 0
    assert pd.isna(proxy.market_ret_3d.loc[24])
    assert proxy.market_ret_3d.loc[25] == 0
    assert pd.isna(proxy.market_drawdown_20d.loc[41])
    assert proxy.market_drawdown_20d.loc[42] == 0
    rolling = relative_features(closes["A"], proxy).iloc[:, -3:]
    assert rolling.isna().all().all()


def make_prices():
    dates = pd.bdate_range("2024-01-01", periods=85)
    frames = []
    for stock in (1, 2):
        close = 100 + stock * np.arange(len(dates), dtype=float)
        frames.append(pd.DataFrame({
            "stock_id": stock, "symbol": str(stock), "trading_date": dates, "close": close,
            "open": close, "high": close, "low": close, "volume": 100,
        }))
    return pd.concat(frames, ignore_index=True), dates


def test_context_uses_unlabeled_stocks_and_preserves_corrected_baseline():
    prices, dates = make_prices()
    prices = prices.loc[~(prices.stock_id.eq(2) & prices.trading_date.eq(dates[55]))]
    baseline, _ = build_dataset(prices)
    enhanced, counts = build_dataset(prices, market_context=True)
    pd.testing.assert_frame_equal(enhanced[baseline.columns], baseline)
    assert list(enhanced.columns[-len(CONTEXT_FEATURES):]) == CONTEXT_FEATURES
    date = dates[50]
    assert enhanced.loc[enhanced.trading_date.eq(date), "stock_id"].tolist() == [1]
    daily = counts["market_proxy_daily_counts"]
    assert daily[str(date.date())]["return_contributors"] == 2
    assert daily[str(dates[18].date())]["return_contributors"] == 0
    assert daily[str(dates[19].date())]["return_contributors"] == 2


def test_history_invariant_to_later_prices_flags_and_unobserved_dates():
    prices, dates = make_prices()
    prices = prices.loc[prices.trading_date.ne(dates[55])]
    prefix, _ = build_dataset(prices.loc[prices.trading_date.le(dates[62])], market_context=True)
    future = prices.trading_date.gt(dates[62])
    prices.loc[future, ["open", "high", "low", "close"]] *= 2
    extended, counts = build_dataset(prices, market_context=True)
    lower_threshold, _ = build_dataset(prices, max_daily_move=0.001, market_context=True)
    assert not extended[SUSPECT_COL].equals(lower_threshold[SUSPECT_COL])
    pd.testing.assert_frame_equal(extended[MARKET_FEATURES], lower_threshold[MARKET_FEATURES])
    comparable = extended.loc[extended.trading_date.le(prefix.trading_date.max())].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix[FEATURES + CONTEXT_FEATURES], comparable[FEATURES + CONTEXT_FEATURES])
    assert str(dates[55].date()) not in counts["market_proxy_daily_counts"]


def test_eligibility_denominator_grows_until_the_window_is_full():
    observed = pd.Series([True] * 19 + [False, True] + [True] * 39 + [False] * 12 + [True])
    eligible = trailing_eligibility(observed, Eligibility())
    assert not eligible.iloc[18]
    assert eligible.iloc[20]
    assert not eligible.iloc[-1]


def test_proxy_clipping_preserves_stock_inputs_targets_and_breadth():
    prices, dates = make_prices()
    jump = prices.stock_id.eq(1) & prices.trading_date.ge(dates[50])
    prices.loc[jump, ["open", "high", "low", "close"]] *= 2
    original = prices.copy()
    raw, _ = build_dataset(prices, market_context=True)
    clipped, counts = build_dataset(prices, market_context=True, clip_proxy=True)
    pd.testing.assert_frame_equal(prices, original)
    unchanged = [col for col in raw if col not in CONTEXT_FEATURES]
    pd.testing.assert_frame_equal(clipped[unchanged], raw[unchanged])
    pd.testing.assert_series_equal(clipped.market_advance_fraction, raw.market_advance_fraction)
    pd.testing.assert_series_equal(clipped.market_above_sma20_fraction, raw.market_above_sma20_fraction)
    event = clipped.loc[clipped.trading_date.eq(dates[50])]
    expected_market = (0.10 + event.loc[event.stock_id.eq(2), "ret_1d"].iloc[0]) / 2
    assert (event.market_ret_1d == expected_market).all()
    np.testing.assert_allclose(event.relative_ret_1d, event.ret_1d - expected_market)
    assert counts["proxy_clipping"]["clipped_returns"] == 1
    assert counts["proxy_clipping"]["affected_sessions"] == 1
