"""Validate and store listing details independently of platform-specific markup."""

from __future__ import annotations

import logging
import time
from urllib.parse import urlsplit

from .. import db
from ..browser import FetchError
from ..diagnostics import SITES, issue
from ..models import DeadlineReached, ListingClosed, ParseError, ParsedItem
from ..utils import now_msk
from .avito import PLATFORM as AVITO
from .pages import save_html

log = logging.getLogger("realty")


class IdMismatch(ParseError):
    """The response belongs to a different listing."""


def store_item(run, lid, url, result, kind, identify, parse) -> ParsedItem | str:
    """Verify the final URL and parsed ID before replacing stored details."""
    if kind not in ("ok", "not_found", "closed"):
        return "failed"
    try:
        if result.final_url != url:
            source = (urlsplit(url).hostname or "").removeprefix("www.")
            target = (urlsplit(result.final_url).hostname or "").removeprefix("www.")
            if (run.platform == AVITO and target != source) or identify(result.final_url) != lid:
                raise IdMismatch("Карточка перенаправлена на другой адрес")
        if kind in ("not_found", "closed"):
            status = "removed" if kind == "not_found" else "closed"
            detail = f"HTTP {result.status}" if status == "removed" else "Объявление закрыто"
            db.set_status(run.con, run.platform, lid, status, result.fetched_at, detail)
            return status
        item = parse(result, url)
        if str(item.listing.get("listing_id")) != lid:
            raise IdMismatch("ID в карточке не совпадает с ID в выдаче")
    except ListingClosed as exc:
        db.set_status(run.con, run.platform, lid, "closed", result.fetched_at, str(exc))
        return "closed"
    except ParseError as exc:
        # Keep the last valid snapshot intact when parsing fails.
        debug = run.cfg.path("debug", f"{run.platform}_{run.run_id}_parse_{lid}.html.gz")
        save_html(debug, result.html)
        raise type(exc)(f"{exc}. Диагностика — {debug.name}") from exc

    raw_path = None
    if run.platform != AVITO or run.cfg.avito.save_raw_items:
        folder = result.fetched_at.date().isoformat() if run.platform == AVITO else str(run.run_id)
        path = run.cfg.path("raw", run.platform, "items", folder, f"{lid}.html.gz")
        save_html(path, result.html)
        raw_path = str(path.relative_to(run.cfg.data_path))
    db.upsert_item(run.con, run.platform, item, run.run_id, result.fetched_at, raw_path)
    return item


def collect_items(run, mode, limit, read, stats=None):
    """Select eligible listings and count each outcome. Access restrictions propagate to the runner."""
    rows = db.select_items(run.con, run.platform, mode, limit, now_msk(),
                           run.cfg.avito.refresh_after_days if run.platform == AVITO else 30, run.run_id)
    if stats is None:
        stats = {}
    stats.update(selected=len(rows), parsed=0, failed=0, parse_error=0, removed=0, closed=0)
    site = SITES.get(run.platform, run.platform)
    task = {"new": "новые карточки", "refresh": "обновление карточек",
            "verify": "проверка пропавших объявлений"}.get(mode, "разбор карточек")
    log.info("%s — %s, в очереди %d", site, task, len(rows))
    for pos, row in enumerate(rows, 1):
        try:
            if run.deadline is not None and time.monotonic() >= run.deadline:
                raise DeadlineReached()
            outcome = read(row["listing_id"], row["url"])
        except DeadlineReached:
            stats["stopped_by_deadline"] = 1
            break
        except (ParseError, FetchError) as exc:
            outcome = "parse_error" if isinstance(exc, ParseError) else "failed"
            kind = "id_mismatch" if isinstance(exc, IdMismatch) else (
                "parse_error" if isinstance(exc, ParseError) else "fetch_error")
            db.log_error(run.con, run.run_id, run.platform, "item", row["url"], kind, str(exc), now_msk())
            log.warning("%s — карточка %s. %s", site, row["listing_id"], issue(kind, exc))
            log.debug("Карточка %s — %s", row["listing_id"], exc)
        if isinstance(outcome, ParsedItem):
            key = "status_" + outcome.status
            stats[key] = stats.get(key, 0) + 1
            if outcome.source == "dom":
                stats["dom_fallback"] = stats.get("dom_fallback", 0) + 1
            outcome = "parsed"
        stats[outcome] += 1
        if pos % 25 == 0:
            log.info("%s — пройдено %d/%d, разобрано %d", run.platform, pos, len(rows), stats["parsed"])
    return stats
