"""Export pending FinBERT inputs or validate and append scored Colab output."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from marketsense.db.connection import insert_ignore_duplicates, session_scope
from marketsense.db.models import NewsArticle as News, SentimentFeature as Score
from marketsense.features.model_b import VARIANTS
from marketsense.sentiment.processor import MODEL_NAME, VERIFIED_MAX_LENGTH, VERIFIED_REVISION, SentimentScores
from scripts.export_news_for_finbert import clean_scoring_text
from scripts.import_finbert_scores import KEY, SCORE_COLUMNS, validate_scores

INPUT_COLUMNS = ["news_id", "source", "published_at_utc", "text_headline", "text_headline_lead"]
METADATA = dict(model_name=MODEL_NAME, model_revision=VERIFIED_REVISION, max_length=VERIFIED_MAX_LENGTH)


def normalize_timestamps(frame):
    return frame.assign(published_at_utc=pd.to_datetime(frame["published_at_utc"], utc=True)
                        .astype("datetime64[ns, UTC]"))


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cohort(session, ids=None, limit=None):
    query = select(News).where(News.relevance_status == "include").order_by(News.news_id)
    if ids is None:
        scored = [select(Score.news_id).where(Score.news_id == News.news_id, Score.model_name == MODEL_NAME,
                                             Score.text_variant == variant).exists() for variant in VARIANTS]
        query = query.where(~(scored[0] & scored[1])).limit(limit)
    else:
        query = query.where(News.news_id.in_(ids)).with_for_update(read=True)
    articles = session.scalars(query).all()
    frame = pd.DataFrame(
        [(article.news_id, article.source, article.published_at,
          *clean_scoring_text(article.headline, article.article_text)) for article in articles],
        columns=INPUT_COLUMNS,
    )
    return normalize_timestamps(frame), {article.news_id: article.stock_id for article in articles}


def export_pending(session, output, limit=None):
    frame, _ = cohort(session, limit=limit)
    if frame.empty:
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        frame.to_parquet(stream, index=False)
    return len(frame)


def import_pending(session, original, results, input_hash):
    if original.empty:
        raise ValueError("The exported batch is empty.")
    validate_scores(results, expected_rows=len(original))
    if tuple(original.columns) != tuple(INPUT_COLUMNS):
        raise ValueError("Unexpected export schema.")
    for column, expected in dict(**METADATA, input_sha256=input_hash).items():
        if not results[column].eq(expected).fillna(False).all():
            raise ValueError(f"Incorrect score provenance: {column}.")
    original = normalize_timestamps(original.sort_values("news_id").reset_index(drop=True))
    results = normalize_timestamps(results.sort_values("news_id").reset_index(drop=True))
    pd.testing.assert_frame_equal(original, results[INPUT_COLUMNS])
    ids = original["news_id"].tolist()
    live, stock_ids = cohort(session, ids)
    pd.testing.assert_frame_equal(original, live)

    rows = []
    for variant, prefix in VARIANTS.items():
        for news_id, pos, neu, neg in results[["news_id", f"{prefix}_pos", f"{prefix}_neu", f"{prefix}_neg"]].itertuples(index=False):
            rows.append(dict(news_id=news_id, stock_id=stock_ids[news_id], model_name=MODEL_NAME,
                             text_variant=variant, sentiment_label=SentimentScores(pos, neu, neg).label,
                             **dict(zip(SCORE_COLUMNS, (pos, neu, neg), strict=True))))
    inserted = insert_ignore_duplicates(session, Score, rows, KEY)
    stored = {(row.news_id, row.text_variant): row for row in session.scalars(
        select(Score).where(Score.news_id.in_(ids), Score.model_name == MODEL_NAME, Score.text_variant.in_(VARIANTS))
    )}
    for row in rows:
        actual = stored.get((row["news_id"], row["text_variant"]))
        if (actual is None or actual.sentiment_label != row["sentiment_label"]
                or any(abs(float(getattr(actual, key)) - row[key]) > 5.00001e-6 for key in SCORE_COLUMNS)):
            raise ValueError("Existing or inserted scores differ at database precision; batch rolled back.")
    return dict(verified_articles=len(ids), verified_scores=len(rows), inserted_scores=inserted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("output", type=Path)
    export.add_argument("--limit", type=int)
    load = commands.add_parser("import")
    load.add_argument("input", type=Path)
    load.add_argument("scored", type=Path)
    args = parser.parse_args()
    with session_scope() as session:
        if args.command == "export":
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be positive")
            result = dict(pending_exported=export_pending(session, args.output, args.limit))
        else:
            result = import_pending(session, pd.read_parquet(args.input), pd.read_parquet(args.scored), checksum(args.input))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
