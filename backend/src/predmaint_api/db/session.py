"""Database engine and session factory."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from predmaint_api.config import ApiSettings


def build_engine(settings: ApiSettings) -> Engine:
    """Create the connection pool.

    Sessions run in UTC, so ``timestamptz`` values always come back as UTC
    regardless of the server's configured time zone. ``pool_pre_ping`` replaces
    connections that the database closed (for example after a restart).
    """
    return create_engine(
        settings.sqlalchemy_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
        connect_args={"options": "-c timezone=utc", "connect_timeout": 5},
    )


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    # expire_on_commit=False: objects stay readable after the service commits,
    # so they can be serialised into the response without another query.
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
