# MarketSense

MarketSense is an academic financial intelligence dashboard for the Pakistan Stock Exchange (PSX). It combines daily market data, financial news sentiment, and explainable machine learning to study the direction of stock closes over five observed trading sessions.

## Research question

Does adding financial news sentiment improve five-session stock direction classification over a technical baseline on the same stock-session observations? MarketSense compares two ways to represent news, evaluates the resulting models on chronological splits, and examines what each model uses to produce an individual score.

## Application and architecture

- **Market overview** summarizes breadth across tracked stocks, stored news sentiment, and data freshness. The official KSE-100 level is unavailable without a verified feed.
- **Stock analysis** shows completed daily OHLCV, price history, RSI, and MACD.
- **News and sentiment** provides a filterable news feed, FinBERT scores, and sentiment distributions.
- **Predictions and methodology** show five-session direction, the model's uncalibrated upward score, signed SHAP contributions, and the frozen evaluation. Historical replay and operational requests use distinct availability rules.

```mermaid
flowchart LR
    P[PSX daily bars] --> T[Technical features]
    N[Financial news] --> S[Relevance screening and FinBERT]
    S --> W[Market and company sentiment windows]
    T --> D[(PostgreSQL)]
    W --> D
    D --> A[FastAPI]
    A --> M[Frozen XGBoost inference and TreeSHAP]
    M --> A
    A --> U[React dashboard]
```

## Frozen research dataset

| Item | Specification |
| --- | --- |
| Unit of analysis | One stock on one observed PSX session |
| Stock coverage | 100 stocks and 134,993 eligible stock-session rows before boundary purging |
| Prediction dates | 18 February 2020 to 25 September 2026 |
| Historical news cohort | 8,149 eligible articles with exact publication times, scored in both text variants |
| Inputs | Daily open, high, low, close and volume, plus eligible financial news |

The frozen cohort is the basis of the reported experiments. Subsequent price and news refreshes update the operational database separately. They do not enter the frozen comparison or alter the model thresholds.

## Preprocessing and feature engineering

The price pipeline validates and aligns daily bars on the observed market calendar. Features use completed bars and trailing observations only. The technical representation has 18 features covering returns, intraday ranges and gaps, moving-average ratios, volatility, trading volume, RSI, and MACD.

The news pipeline deduplicates articles, applies relevance screening, maps company mentions, and cleans text before scoring. FinBERT produces positive, negative, and neutral probabilities for the headline and for the headline plus its available cleaned lead. Each variant contributes 36 features from market-wide and company-specific news over one, three, and five observed sessions. Features capture mean class probabilities, net sentiment, article counts, and news-presence indicators.

The historical research reconstructs news availability using exact publication timestamps and an inclusive 17:00 Pakistan time cutoff. Later publications enter subsequent windows. This reconstruction cannot establish that a historical item was retrieved, stored, and scored by that cutoff. Operational B2 requires evidence of complete sentiment coverage and qualifying inputs available by the cutoff. The service explicitly falls back to E0 when these conditions are unmet.

## Target and model specifications

The binary target is whether the **raw close increases** from the prediction session to the fifth subsequent observed market session. The down-or-flat class includes unchanged closes. The final models use XGBoost. The classifier selects the up class when its score meets the model's frozen threshold.

| Model | Inputs | Features | Boosting rounds | Up threshold | Application role |
| --- | --- | ---: | ---: | ---: | --- |
| E0 | Technical indicators | 18 | 318 | 0.525 | Default operational baseline |
| B1 | Technical indicators and headline sentiment | 54 | 9 | 0.500 | Research comparison |
| B2 | Technical indicators and headline-plus-lead sentiment | 54 | 122 | 0.465 | Experimental hybrid |

E0 uses a smaller input set that does not require verified news coverage. The historical test did not establish a dependable gain from either hybrid, so B2 remains experimental even where sentiment inputs meet the operational requirements.

## Chronological evaluation

Models share the same training, validation, and test observations. Split assignment follows prediction dates. Purging removed 942 boundary rows whose five-session target windows would cross into the next split, leaving 87,086 training rows, 22,928 validation rows, and 24,037 test rows. Validation starts on 8 October 2024 and supports model selection, early stopping, and threshold selection. The reserved v2 test spans 1 October 2025 to 25 September 2026. That period had previously been inspected under the legacy methodology.

Validation ROC-AUC was **0.5189** for E0, **0.5221** for B1, and **0.5322** for B2. B2's paired validation advantage was **+0.0133** ROC-AUC with a 95% interval of **[−0.0206, +0.0525]**. It was selected as the experimental hybrid candidate for the frozen historical comparison.

## Final historical test results

| Model | ROC-AUC | 95% ROC-AUC interval | Accuracy | Balanced accuracy | Precision | Recall | F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | 0.5095 | [0.4841, 0.5337] | 0.5396 | 0.5055 | 0.4595 | 0.1949 | 0.2737 |
| B1 | 0.5228 | [0.4828, 0.5516] | 0.5549 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| B2 | 0.4998 | [0.4410, 0.5437] | 0.4977 | 0.5139 | 0.4557 | 0.6617 | 0.5397 |

Paired ROC-AUC differences use 300 shared bootstrap replicates with blocks of ten consecutive test dates.

| Comparison | Δ ROC-AUC | 95% paired interval | p-value |
| --- | ---: | --- | ---: |
| B1 − E0 | +0.0132 | [−0.0326, +0.0457] | 0.5282 |
| B2 − E0 | −0.0097 | [−0.0613, +0.0331] | 0.7309 |

Both paired intervals include zero. Sentiment did not establish a statistically dependable improvement over E0. B1 classified every test row as down or flat at its frozen threshold. B2 showed higher up-class recall and lower accuracy than E0 at their respective thresholds. The overall results show limited historical discrimination.

[Validation artifact](model_b_v2_validation_20261203T153129936139Z/validation_config_and_metrics.json) · [Frozen historical test report](model_b_v2_final_20261203T163824958457Z/final_evaluation.json) · [Inference manifest](model_b_v2_final_20261203T163824958457Z/inference_manifest.json)

## Explainability and technology

TreeSHAP decomposes a frozen model's raw log-odds score into a baseline and signed feature contributions. The dashboard shows which observed features moved the score up or down for a given prediction. Contributions describe model behavior and cannot establish causation.

| Layer | Technology |
| --- | --- |
| Interface | React, Vite, Recharts |
| Service and data | Python, FastAPI, SQLAlchemy, PostgreSQL |
| Research and inference | pandas, NumPy, XGBoost, scikit-learn, TreeSHAP |
| News sentiment | [ProsusAI/FinBERT](https://huggingface.co/ProsusAI/finbert), Transformers, PyTorch |

Legacy research code and notebooks are retained for provenance. The v2 artifacts above define the final comparison. Raw historical datasets and publisher archives are held separately.

## Limitations and future work

The reserved historical test was previously inspected during legacy research, so it is not an untouched external evaluation. Raw closes can reflect splits, bonuses, dividends, and other corporate actions. News coverage and precise publication times vary by source. FinBERT measures textual sentiment, while score availability and calibration impose separate constraints. The application is intended for academic analysis and does not provide trading recommendations.

Future work includes prospective timestamped news and score collection, evaluation on a new untouched period, corporate-action-adjusted targets, and out-of-sample probability calibration.
