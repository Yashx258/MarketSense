from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat

Model = Literal["E0", "B2"]
Variant = Literal["headline_lead", "headline", "legacy_full_text"]
Label = Literal["positive", "negative", "neutral", "unscored"]
Timeframe = Literal["1M", "3M", "6M", "1Y"]


class StockInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    symbol: str
    company_name: str | None
    sector: str | None
    is_kse100: bool
    status: str


class StockDetail(StockInfo):
    latest_close: FiniteFloat | None
    previous_close: FiniteFloat | None
    change: FiniteFloat | None
    change_percent: FiniteFloat | None
    trading_date: date | None
    price_stored_at: datetime | None
    metadata_updated_at: datetime


class Observation(BaseModel):
    date: date
    open: FiniteFloat | None
    high: FiniteFloat | None
    low: FiniteFloat | None
    close: FiniteFloat
    volume: int | None
    rsi: FiniteFloat | None
    macd: FiniteFloat | None
    signal: FiniteFloat | None
    histogram: FiniteFloat | None


class History(BaseModel):
    symbol: str
    timeframe: Timeframe
    change: FiniteFloat | None
    change_percent: FiniteFloat | None
    observations: list[Observation]


class Scores(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    positive_score: FiniteFloat
    negative_score: FiniteFloat
    neutral_score: FiniteFloat
    sentiment_label: Literal["positive", "negative", "neutral"]
    processed_at: datetime


class Article(BaseModel):
    article_id: int
    headline: str
    source: str
    published_at: datetime | None
    published_date: date | None
    time_precision: str
    symbols: list[str]
    lead_text: str | None
    url: str | None
    sentiment: Scores | None


class NewsPage(BaseModel):
    variant: Variant
    sentiment_model: str
    page: int
    page_size: int
    total: int
    items: list[Article]


class SentimentSummary(BaseModel):
    variant: Variant
    sentiment_model: str
    positive: int
    negative: int
    neutral: int
    unscored: int
    latest_scored_publication_at: datetime | None


class Breadth(BaseModel):
    advancing: int
    declining: int
    unchanged: int
    without_comparison: int
    comparison_session: date | None


class OfficialIndex(BaseModel):
    status: Literal["unavailable"] = "unavailable"
    value: None = None
    change_percent: None = None


class Overview(BaseModel):
    stocks_tracked: int
    latest_market_session: date | None
    market_breadth: Breadth
    kse100: OfficialIndex
    news_sentiment: SentimentSummary


class Freshness(BaseModel):
    latest_price_date: date | None
    latest_news_date: date | None
    latest_scored_news_date: date | None
    latest_sentiment_processed_at: datetime | None
    price_status: Literal["current", "stale", "unavailable"]
    sentiment_coverage_from: datetime | None
    sentiment_coverage_through: datetime | None
    sentiment_coverage_status: Literal["current", "stale", "unverified"]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database_available: bool
    models: dict[Model, bool]
    freshness: Freshness | None


class Contribution(BaseModel):
    feature: str
    value: FiniteFloat
    contribution: FiniteFloat


class SentimentAvailability(BaseModel):
    status: Literal["not_required", "ready", "no_news", "unscored", "stale", "unverified"]
    market_articles: int | None = None
    company_articles: int | None = None
    unscored_articles: int | None = None
    latest_scored_publication_at: datetime | None = None
    coverage_through: datetime | None = None
    operationally_unavailable_articles: int | None = None


class Prediction(BaseModel):
    symbol: str
    prediction_timestamp: datetime
    generated_at: datetime
    prediction_mode: Literal["operational", "historical_replay"]
    latest_available_data_timestamp: datetime
    latest_price_stored_at: datetime
    requested_model: Model
    model: Model
    model_version: str
    technical_only: bool
    experimental_hybrid: bool
    fallback_reason: str | None
    horizon_sessions: Literal[5]
    predicted_direction: Literal["up", "down_or_flat"]
    probability_up: FiniteFloat
    classification_threshold: FiniteFloat
    shap_output_space: Literal["raw_log_odds"]
    shap_baseline: FiniteFloat
    top_shap_features: list[Contribution]
    price_status: Literal["current", "stale"]
    sentiment: SentimentAvailability
    research_limitations: list[str]


class HistoricalMetrics(BaseModel):
    model: Literal["E0", "B1", "B2"]
    threshold: FiniteFloat
    roc_auc: FiniteFloat
    accuracy: FiniteFloat
    balanced_accuracy: FiniteFloat
    precision: FiniteFloat
    recall: FiniteFloat
    f1: FiniteFloat
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    roc_auc_ci95: tuple[FiniteFloat, FiniteFloat]
    balanced_accuracy_ci95: tuple[FiniteFloat, FiniteFloat]


class PairedAUC(BaseModel):
    model: Literal["B1", "B2"]
    reference: Literal["E0"]
    delta_roc_auc: FiniteFloat
    ci95: tuple[FiniteFloat, FiniteFloat]
    replicates: int
    p_value: FiniteFloat


class FrozenEvaluation(BaseModel):
    model_config = ConfigDict(extra="allow")

    test: dict[Literal["E0", "B1", "B2"], HistoricalMetrics]
    paired: list[PairedAUC]
    test_rows: int
    test_start: date
    last_test_prediction_date: date
    historical_test_previously_inspected_under_legacy_methodology: bool


class Evaluation(BaseModel):
    frozen_evaluation: FrozenEvaluation
    research_limitations: list[str]
