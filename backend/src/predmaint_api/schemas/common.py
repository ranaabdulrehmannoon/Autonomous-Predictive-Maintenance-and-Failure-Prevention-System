"""Schema building blocks shared by every resource."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Generic, TypeVar

from fastapi import Query
from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict

T = TypeVar("T")


class ApiModel(BaseModel):
    """Base of response models: built from ORM objects, immutable."""

    model_config = ConfigDict(from_attributes=True)


class InputModel(BaseModel):
    """Base of request bodies: unknown fields are rejected, strings are trimmed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]
"""A timestamp that must carry a time zone and is normalised to UTC."""


class Page(ApiModel, Generic[T]):
    """One page of a list, with the totals needed to render pagination."""

    items: list[T]
    total: int
    page: int
    page_size: int
    pages: int

    @classmethod
    def build(cls, items: list[Any], total: int, params: PageParams) -> Page[T]:
        pages = (total + params.page_size - 1) // params.page_size if total else 0
        return cls(
            items=items, total=total, page=params.page, page_size=params.page_size, pages=pages
        )


class PageParams:
    """Pagination query parameters shared by every list endpoint."""

    def __init__(
        self,
        page: Annotated[int, Query(ge=1, description="Page number, starting at 1")] = 1,
        page_size: Annotated[int, Query(ge=1, le=100, description="Items per page (max 100)")] = 20,
    ) -> None:
        self.page = page
        self.page_size = page_size

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Envelope of every error response."""

    error: ErrorBody


class Message(BaseModel):
    message: str
