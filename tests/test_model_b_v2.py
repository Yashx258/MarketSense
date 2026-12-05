import numpy as np
import pandas as pd
import pytest

from marketsense.features.model_b import add_sentiment_features
from scripts.build_model_b_v2_dataset import verified_calendar


def test_calendar_rejects_shifted_label_endpoint_and_retains_warmup():
    dates = pd.bdate_range("2024-01-01", periods=15)
    raw = pd.DataFrame({
        "stock_id": 1, "symbol": "AAA", "trading_date": dates,
        "created_at": dates.tz_localize("UTC") + pd.Timedelta(hours=13),
        "open": 100, "high": 100, "low": 100, "close": 100, "volume": 100,
    })
    raw.loc[6, "created_at"] -= pd.Timedelta(hours=2)
    observed = dates.delete(6)
    base = pd.DataFrame({"trading_date": [observed[5]], "label_end_date": [observed[10]]})
    assert verified_calendar(base, raw, "17:00").equals(observed)
    base["label_end_date"] = observed[11]
    with pytest.raises(ValueError, match="label endpoints"):
        verified_calendar(base, raw, "17:00")


def test_future_news_and_labels_cannot_change_historical_sentiment_features():
    calendar = pd.bdate_range("2024-02-01", periods=14)
    date = calendar[8]
    base = pd.DataFrame({"symbol": ["AAA"], "trading_date": [date],
                         "target_direction_5d": [0], "corp_action_suspect_5d": [True]})
    articles = pd.DataFrame({
        "news_id": [1, 2], "text_variant": ["headline", "headline"],
        "published_at": [f"{date.date()} 17:00+05:00", f"{date.date()} 17:01+05:00"],
        "matched_tickers": [["AAA"], ["AAA"]], "pos": [0.2, 1.0], "neg": [0.5, 0.0], "neu": [0.3, 0.0],
    })
    first, groups = add_sentiment_features(base, articles.iloc[:1], calendar)
    second, _ = add_sentiment_features(base.assign(target_direction_5d=1, corp_action_suspect_5d=False),
                                       articles, calendar)
    columns = groups["hl"] + groups["hl_lead"]
    np.testing.assert_array_equal(first[columns], second[columns])
    assert second.loc[0, "hl_market_pos_1d"] == pytest.approx(0.2)
