"""Engine/session factory + dialect-aware idempotent insert helpers."""
from __future__ import annotations
from contextlib import contextmanager
from typing import Iterable, Iterator, Sequence
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from marketsense.config import database_url

_engine: Engine | None = None


def get_engine(url: str | None = None) -> Engine:
    """Return the shared engine (built from env vars), or a fresh engine for an explicit url (tests)."""
    global _engine
    if url is not None:
        return create_engine(url, future=True)
    if _engine is None:
        url = database_url()
        options = {"connect_timeout": 10} if url.startswith("postgresql") else {}
        _engine = create_engine(url, pool_pre_ping=True, future=True, connect_args=options)
    return _engine


class RefreshBusy(RuntimeError):
    """Another refresh process owns the operation's database lock."""


@contextmanager
def refresh_lock(operation: str) -> Iterator[None]:
    """Hold a session lock across the collector's individual commits."""
    keys = {"market": 1, "news": 2, "sentiment": 3, "daily": 4}
    with get_engine().connect() as connection:
        connection = connection.execution_options(isolation_level="AUTOCOMMIT")
        # Closing this detached connection releases the lock even on failure.
        connection.detach()
        acquired = connection.scalar(
            text("SELECT pg_try_advisory_lock(1297302862, :key)"), {"key": keys[operation]}
        )
        if not acquired:
            raise RefreshBusy(operation)
        yield


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    engine = engine or get_engine()
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def dialect_insert(session: Session):
    name = session.get_bind().dialect.name
    if name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif name == "sqlite":                    # used only by unit tests
        from sqlalchemy.dialects.sqlite import insert
    else:
        raise NotImplementedError(f"Unsupported dialect: {name}")
    return insert


def insert_ignore_duplicates(session: Session, model, rows: Sequence[dict], conflict_cols: Iterable[str],
                             chunk: int = 1000, index_where=None) -> int:
    """INSERT ... ON CONFLICT DO NOTHING. Returns number of rows actually inserted.

    `index_where` is REQUIRED when the conflict target is a PARTIAL unique index (e.g. news_articles.url,
    unique only WHERE url IS NOT NULL): PostgreSQL otherwise raises 'no unique or exclusion constraint
    matching the ON CONFLICT specification'.
    """
    inserted = 0
    for i in range(0, len(rows), chunk):
        stmt = (dialect_insert(session)(model).values(list(rows[i:i + chunk]))
                .on_conflict_do_nothing(index_elements=list(conflict_cols), index_where=index_where))
        inserted += max(session.execute(stmt).rowcount or 0, 0)
    return inserted


def upsert(session: Session, model, rows: Sequence[dict], conflict_cols: Iterable[str],
           update_cols: Iterable[str], chunk: int = 1000) -> int:
    """INSERT ... ON CONFLICT DO UPDATE (for *derived* tables that are safe to recompute)."""
    total = 0
    for i in range(0, len(rows), chunk):
        ins = dialect_insert(session)(model).values(list(rows[i:i + chunk]))
        stmt = ins.on_conflict_do_update(index_elements=list(conflict_cols),
                                         set_={c: getattr(ins.excluded, c) for c in update_cols})
        total += max(session.execute(stmt).rowcount or 0, 0)
    return total
