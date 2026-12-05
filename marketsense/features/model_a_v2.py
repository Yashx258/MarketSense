"""Point-in-time cohort construction for the Model A v2 technical baseline."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from marketsense.features.market_context import (
    CONTEXT_FEATURES, MARKET_FEATURES, PROXY_RETURN_CLIP, build_market_proxy, relative_features,
)
from marketsense.features.model_a import (
    FEATURES, HORIZON, NON_FEATURE_COLS, RETURN_COL, TARGET_COL, _features_for_stock,
)
from marketsense.features.technical import compute_indicators

OHLCV = ["open", "high", "low", "close", "volume"]
SUSPECT_COL = "corp_action_suspect_5d"


@dataclass(frozen=True)
class Eligibility:
    window_sessions: int = 60
    min_observations: int = 20
    min_coverage: float = 0.80

    def __post_init__(self):
        if not 1 <= self.min_observations <= self.window_sessions:
            raise ValueError("Minimum observations must be between one and the window length.")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("Minimum coverage must be in (0, 1].")


def trailing_eligibility(observed: pd.Series, policy: Eligibility) -> pd.Series:
    """Compute eligibility on a session index beginning at the first valid bar."""
    window = observed.rolling(policy.window_sessions, min_periods=1)
    return observed & window.sum().ge(policy.min_observations) & window.mean().ge(policy.min_coverage)


def clean_price_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Return sorted bars with a valid date and close after intraday screening."""
    prices = prices[["stock_id", "symbol", "trading_date", *OHLCV]].copy()
    prices["trading_date"] = pd.to_datetime(prices["trading_date"])
    prices[OHLCV] = prices[OHLCV].apply(pd.to_numeric, errors="coerce")
    prices[OHLCV] = prices[OHLCV].where(np.isfinite(prices[OHLCV]))
    prices[OHLCV[:-1]] = prices[OHLCV[:-1]].where(prices[OHLCV[:-1]].gt(0))
    prices["volume"] = prices["volume"].where(prices["volume"].ge(0))
    valid = prices["trading_date"].notna() & prices["close"].notna()
    clean = prices.loc[valid].sort_values("trading_date")
    if clean.duplicated(["stock_id", "trading_date"]).any():
        raise ValueError("Expected one close per stock and trading date.")
    return clean


def build_dataset(prices: pd.DataFrame, policy: Eligibility = Eligibility(), max_daily_move: float = 0.10,
                  *, market_context: bool = False, clip_proxy: bool = False):
    """Build the primary labeled cohort from bars already screened for intraday inserts."""
    if not np.isfinite(max_daily_move) or max_daily_move <= 0:
        raise ValueError("Maximum daily move must be positive and finite.")
    if clip_proxy and not market_context:
        raise ValueError("Proxy clipping requires market context.")
    clean = clean_price_bars(prices)
    calendar = pd.DatetimeIndex(clean["trading_date"].unique(), name="trading_date")
    closes = clean.pivot(index="trading_date", columns="stock_id", values="close").reindex(calendar)
    eligibility = {}
    for stock_id, close in closes.items():
        observed = close.loc[close.first_valid_index():].notna()
        eligibility[stock_id] = trailing_eligibility(observed, policy)
    proxy = None
    if market_context:
        panel = pd.DataFrame(eligibility, index=calendar).eq(True)
        proxy = build_market_proxy(closes, panel, clip_constituents=clip_proxy)
    frames = []
    eligible_rows = 0
    valid_labels = 0
    never_eligible = []
    for stock_id, stock in clean.groupby("stock_id"):
        indicators = compute_indicators(stock)
        bars = stock.set_index("trading_date").join(indicators.set_index("trading_date"))
        eligible = eligibility[stock_id]
        if not eligible.any():
            never_eligible.append(stock["symbol"].iloc[0])
        features = _features_for_stock(bars, calendar, HORIZON, max_daily_move)
        features = features.loc[eligible.reindex(features.index)]
        eligible_rows += len(features)
        features = features.loc[np.isfinite(features[RETURN_COL])]
        valid_labels += len(features)
        features = features.loc[np.isfinite(features[FEATURES]).all(axis=1)]
        if proxy is not None:
            relative = relative_features(closes[stock_id], proxy)
            features = features.join(proxy[MARKET_FEATURES]).join(relative)
        frames.append(features.assign(stock_id=stock_id, symbol=stock["symbol"].iloc[0]))

    if not frames or not any(len(frame) for frame in frames):
        raise ValueError("No eligible rows have complete features and a valid five-session label.")
    columns = NON_FEATURE_COLS + FEATURES + (CONTEXT_FEATURES if market_context else [])
    dataset = pd.concat(frames).reset_index()[columns]
    dataset[TARGET_COL] = dataset[TARGET_COL].astype("int8")
    counts = {
        "bars_without_valid_date_or_close": len(prices) - len(clean),
        "observed_sessions": len(calendar),
        "observed_stock_sessions": len(clean),
        "ineligible_stock_sessions": len(clean) - eligible_rows,
        "stocks_never_eligible": sorted(never_eligible),
        "eligible_rows": eligible_rows,
        "unavailable_or_invalid_labels": eligible_rows - valid_labels,
        "incomplete_feature_rows": valid_labels - len(dataset),
        "primary_rows": len(dataset),
        "suspect_rows": int(dataset[SUSPECT_COL].sum()),
    }
    if proxy is not None:
        count_columns = ["return_contributors", "sma20_contributors", "eligible_stocks"]
        if clip_proxy:
            count_columns.append("clipped_returns")
            raw, clipped = proxy["raw_market_ret_1d"], proxy["market_ret_1d"]
            delta = (clipped - raw).abs()
            largest = delta.idxmax()
            counts["proxy_clipping"] = {
                "absolute_threshold": PROXY_RETURN_CLIP,
                "constituent_returns": int(proxy.return_contributors.sum()),
                "clipped_returns": int(proxy.clipped_returns.sum()),
                "affected_sessions": int(proxy.clipped_returns.gt(0).sum()),
                "raw_daily_min": float(raw.min()),
                "raw_daily_max": float(raw.max()),
                "clipped_daily_min": float(clipped.min()),
                "clipped_daily_max": float(clipped.max()),
                "mean_absolute_daily_change": float(delta.mean()),
                "largest_change_date": str(largest.date()),
                "largest_change_raw_return": float(raw.loc[largest]),
                "largest_change_clipped_return": float(clipped.loc[largest]),
            }
        daily_counts = proxy[count_columns].copy()
        daily_counts.index = daily_counts.index.strftime("%Y-%m-%d")
        counts["market_proxy_daily_counts"] = daily_counts.to_dict(orient="index")
        counts["rows_removed_by_market_context"] = 0
        counts["complete_market_context_rows"] = int(dataset[CONTEXT_FEATURES].notna().all(axis=1).sum())
    return dataset.sort_values(["trading_date", "symbol"]).reset_index(drop=True), counts


def split_dataset(dataset: pd.DataFrame, validation_start, test_start):
    """Split on explicit dates and purge crossing label windows."""
    validation_start, test_start = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if validation_start >= test_start:
        raise ValueError("Validation must start before test.")
    dates, ends = dataset["trading_date"], dataset["label_end_date"]
    return {
        "train": dataset.loc[(dates < validation_start) & (ends < validation_start)],
        "validation": dataset.loc[(dates >= validation_start) & (dates < test_start) & (ends < test_start)],
        "test": dataset.loc[dates >= test_start],
    }


def evaluate_predictions(predictions: pd.DataFrame, score_col: str, *, sensitivity: bool = False):
    """Report ROC-AUC on a scored split, optionally also on its unflagged subset."""
    if not np.isfinite(predictions[score_col]).all():
        raise ValueError("Prediction scores must be finite.")

    def summarize(rows):
        positive = rows[TARGET_COL].eq(1)
        n_pos = int(positive.sum())
        n_neg = len(rows) - n_pos
        auc = None
        if n_pos and n_neg:
            ranks = rows[score_col].rank()
            auc = float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        return {"rows": len(rows), "roc_auc": auc}

    results = {"primary": summarize(predictions)}
    if sensitivity:
        results["corporate_action_sensitivity"] = summarize(predictions.loc[~predictions[SUSPECT_COL]])
    return results
