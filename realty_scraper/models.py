"""Shared records and control-flow exceptions for the three listing platforms."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


class ParseError(Exception):
    """The response could not be parsed as the requested page."""


class ListingClosed(ParseError):
    """The site explicitly says the listing is closed."""


class BlockedError(Exception):
    """Stop collection on the affected platform when access is denied."""


class DeadlineReached(Exception):
    """The shared time budget has expired."""


class BrowserUnavailable(Exception):
    """Chrome could not be started or reached."""


class CollectionInterrupted(Exception):
    """The operator stopped the collection."""


class BrowserClosed(CollectionInterrupted):
    """The attached Chrome process closed during collection."""


@dataclass
class SearchCard:
    listing_id: str
    url: str
    title: str | None = None
    price: int | None = None
    date_label: str | None = None
    address_raw: str | None = None


@dataclass
class SearchPage:
    total_count: int | None
    cards: list[SearchCard]
    has_next: bool
    foreign_skipped: int = 0
    empty: bool = False


@dataclass
class PhotoRef:
    position: int
    url: str
    url_large: str | None = None
    kind: str = "photo"


@dataclass
class ParsedItem:
    listing: dict  # Keys match columns in listings.
    photos: list[PhotoRef] = field(default_factory=list)
    status: str = "active"
    source: str = "hydration"


@dataclass(frozen=True)
class PageReady:
    """Describe the DOM or embedded data needed before capturing a page."""
    selector: str = ""
    script_markers: tuple[str, ...] = ()
    require_heading: bool = False
    expected_id: str = ""
    terminal_selector: str = ""
    # Only known intermediate documents can defer a 401 decision.
    interim_401_selector: str = ""


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None
    html: str
    title: str
    fetched_at: datetime
    elapsed_s: float
