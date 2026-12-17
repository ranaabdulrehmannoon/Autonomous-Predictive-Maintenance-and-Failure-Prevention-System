"""Query helpers shared by every repository: pagination and safe sorting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from sqlalchemy import Select, SQLColumnExpression, func, select
from sqlalchemy.orm import InstrumentedAttribute, Session

from predmaint_api.errors import InvalidInputError
from predmaint_api.schemas.common import PageParams

T = TypeVar("T")
SortColumns = Mapping[str, SQLColumnExpression[Any]]


def apply_sort(
    statement: Select[T],
    sort: str | None,
    allowed: SortColumns,
    *,
    default: str,
    tiebreak: InstrumentedAttribute[Any],
) -> Select[T]:
    """Order ``statement`` by a client-supplied sort key.

    ``sort`` is a field name, optionally prefixed with ``-`` for descending.
    Only names in ``allowed`` are accepted, so clients can never sort by (or
    probe) arbitrary columns. The primary key is always appended as a
    tiebreaker so pages are stable when the sort column has duplicates.

    Raises:
        InvalidInputError: ``sort`` names a field that is not sortable.
    """
    key = sort or default
    descending = key.startswith("-")
    name = key.lstrip("-")
    if name not in allowed:
        raise InvalidInputError(
            f"Cannot sort by '{name}'.",
            details={"sortable_fields": sorted(allowed), "hint": "prefix with '-' for descending"},
        )
    column = allowed[name]
    ordering = column.desc().nulls_last() if descending else column.asc().nulls_last()
    return statement.order_by(ordering, tiebreak.desc() if descending else tiebreak.asc())


def paginate(session: Session, statement: Select[T], params: PageParams) -> tuple[Sequence[T], int]:
    """Run ``statement`` for one page; return ``(rows, total matching rows)``."""
    total = session.scalar(select(func.count()).select_from(statement.order_by(None).subquery()))
    rows = session.scalars(statement.limit(params.page_size).offset(params.offset)).unique().all()
    return rows, int(total or 0)


class Repository:
    """Base class: a repository only ever talks to the session it is given.

    Repositories add, query and flush. They never commit; the service that
    owns the use case decides where the transaction ends.
    """

    def __init__(self, session: Session) -> None:
        self.session = session
