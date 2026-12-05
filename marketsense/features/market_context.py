"""Post-close context from an equal-weight proxy of eligible stocks."""

import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 10, 20)
PROXY_RETURN_CLIP = 0.10
MARKET_FEATURES = [
    *(f"market_ret_{width}d" for width in HORIZONS),
    "market_vol_10d", "market_vol_20d",
    "market_advance_fraction", "market_above_sma20_fraction",
    "market_drawdown_20d", "market_sma20_ratio",
]
RELATIVE_FEATURES = [
    *(f"relative_ret_{width}d" for width in HORIZONS),
    "stock_market_corr_20d", "stock_market_beta_20d", "stock_market_vol_ratio_20d",
]
CONTEXT_FEATURES = MARKET_FEATURES + RELATIVE_FEATURES


def build_market_proxy(closes: pd.DataFrame, eligible: pd.DataFrame, *, clip_constituents=False) -> pd.DataFrame:
    """Aggregate a calendar-aligned, positive close panel and its same-day eligibility."""
    returns = closes.div(closes.shift(1)).sub(1)
    returns = returns.where(np.isfinite(returns) & eligible)
    contributors = returns.count(axis=1)
    raw_daily = returns.mean(axis=1)
    daily = returns.clip(-PROXY_RETURN_CLIP, PROXY_RETURN_CLIP).mean(axis=1) if clip_constituents else raw_daily
    gross = 1 + daily
    # Start a new level segment after gaps rather than bridging an unknown return.
    level = gross.groupby(daily.isna().cumsum()).cumprod()
    sma = closes.rolling(20).mean()
    above_sma = closes.gt(sma).astype(float).where(eligible & sma.notna())

    result = pd.DataFrame(index=closes.index)
    result["market_ret_1d"] = daily
    for width in HORIZONS[1:]:
        result[f"market_ret_{width}d"] = np.expm1(np.log1p(daily).rolling(width).sum())
    for width in (10, 20):
        result[f"market_vol_{width}d"] = daily.rolling(width).std()
    result["market_advance_fraction"] = returns.gt(0).astype(float).where(returns.notna()).mean(axis=1)
    result["market_above_sma20_fraction"] = above_sma.mean(axis=1)
    result["market_drawdown_20d"] = level.div(level.rolling(20).max()).sub(1)
    result["market_sma20_ratio"] = level.div(level.rolling(20).mean()).sub(1)
    result["return_contributors"] = contributors
    result["sma20_contributors"] = above_sma.count(axis=1)
    result["eligible_stocks"] = eligible.sum(axis=1)
    if clip_constituents:
        result["clipped_returns"] = returns.abs().gt(PROXY_RETURN_CLIP).sum(axis=1)
        result["raw_market_ret_1d"] = raw_daily
    return result


def relative_features(close: pd.Series, proxy: pd.DataFrame) -> pd.DataFrame:
    """Align stock and proxy to the same observed sessions before rolling."""
    stock = close.reindex(proxy.index)
    result = pd.DataFrame(index=proxy.index)
    for width in HORIZONS:
        result[f"relative_ret_{width}d"] = stock.div(stock.shift(width)).sub(1) - proxy[f"market_ret_{width}d"]

    market = proxy["market_ret_1d"]
    stock_return = stock.div(stock.shift(1)).sub(1)
    stock_return = stock_return.where(np.isfinite(stock_return) & market.notna())
    paired_market = market.where(stock_return.notna())
    stock_window = stock_return.rolling(20)
    market_window = paired_market.rolling(20)
    stock_vol = stock_window.std()
    market_vol = market_window.std()
    safe_market_vol = market_vol.where(market_vol.gt(0))
    covariance = stock_window.cov(paired_market)
    result["stock_market_corr_20d"] = (
        covariance.div(stock_vol.where(stock_vol.gt(0)) * safe_market_vol).clip(-1, 1)
    )
    result["stock_market_beta_20d"] = covariance.div(safe_market_vol.pow(2))
    result["stock_market_vol_ratio_20d"] = stock_vol.div(safe_market_vol)
    return result.where(np.isfinite(result))
