"""Validation for fetched daily OHLCV before a database insert."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PriceValidation:
    clean: pd.DataFrame
    reasons: dict[str, int]

    @property
    def rejected(self):
        return sum(self.reasons.values())


def clean_price_frame(raw, *, start=None, end=None):
    columns = ["date", "open", "high", "low", "close", "volume"]
    rows = raw[columns].copy()
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce").dt.normalize()
    fields = columns[1:]
    rows[fields] = rows[fields].apply(pd.to_numeric, errors="coerce")
    reasons = Counter()

    def reject(mask, reason):
        nonlocal rows
        reasons[reason] += int(mask.sum())
        rows = rows.loc[~mask].copy()

    reject(rows.date.isna(), "invalid_date")
    if start is not None:
        reject(rows.date < pd.Timestamp(start), "before_requested_range")
    if end is not None:
        reject(rows.date > pd.Timestamp(end), "after_completed_cutoff")
    reject(~np.isfinite(rows[fields]).all(axis=1), "missing_or_nonfinite_ohlcv")
    prices = rows[fields[:-1]]
    reject((prices <= 0).any(axis=1) | (prices >= 10**10).any(axis=1), "invalid_price")
    reject((rows.low > rows[["open", "close"]].min(axis=1))
           | (rows.high < rows[["open", "close"]].max(axis=1)), "outside_daily_range")
    reject((rows.volume < 0) | (rows.volume >= 2**63) | (rows.volume % 1 != 0), "invalid_volume")
    reject(rows.duplicated("date", keep=False), "duplicate_provider_date")
    return PriceValidation(rows.sort_values("date"), {key: count for key, count in reasons.items() if count})
