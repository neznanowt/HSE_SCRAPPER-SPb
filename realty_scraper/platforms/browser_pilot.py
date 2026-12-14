"""Run a bounded collection with a browser-based platform adapter."""

import logging

from .. import db
from ..browser import FetchError
from ..models import ParseError, ParsedItem
from .catalog_daily import fetch_catalog, read_item
from ..report import pilot_report
from ..utils import now_msk

log = logging.getLogger("realty")


def run_browser_pilot(cfg, n, photos, adapter, *, grouped=False):
    from ..pipeline import Runner

    with Runner(cfg, "pilot", platform=adapter.PLATFORM, grouped=grouped) as run:
        search = run.stats["search"] = {"search_pages": 0, "cards": 0}
        items = run.stats["items"] = {"selected": 0, "parsed": 0, "parse_error": 0, "failed": 0}
        seen = set()
        parsed_ids = []
        url = adapter.SEARCH
        while url and len(seen) < n:
            page = search["search_pages"] + 1
            try:
                result = fetch_catalog(run, adapter, url, "search", str(page))
                cards, next_url = adapter.parse_search(result.html, result.final_url, page)
            except (ParseError, FetchError) as exc:
                db.log_error(run.con, run.run_id, run.platform, "search", url, type(exc).__name__, str(exc), now_msk())
                run.status = "partial"
                break
            search["search_pages"] = page
            batch = [card for card in cards if card.listing_id not in seen][:n-len(seen)]
            if not batch:
                log.warning("Страница %d не добавила новых ID", page)
                run.status = "partial"
                break
            for card in batch:
                seen.add(card.listing_id)
                search["cards"] += 1
                items["selected"] += 1
                with run.con:
                    db.upsert_search_card(run.con, run.platform, card, run.run_id, result.fetched_at, len(seen))
                try:
                    outcome = read_item(run, adapter, card.listing_id, card.url)
                    if not isinstance(outcome, ParsedItem):
                        run.status = "partial"
                        continue
                except (ParseError, FetchError) as exc:
                    items["parse_error" if isinstance(exc, ParseError) else "failed"] += 1
                    db.log_error(run.con, run.run_id, run.platform, "item", card.url, type(exc).__name__, str(exc), now_msk())
                    run.status = "partial"
                    continue
                parsed_ids.append(card.listing_id)
                items["parsed"] += 1
            url = next_url
        if len(seen) < n:
            run.status = "partial"
        run.close_browser()
        if photos and parsed_ids:
            from ..photos import download_pending
            stats = download_pending(run.con, cfg, run.platform, run.run_id, referer=adapter.ORIGIN + "/", listing_ids=parsed_ids)
            run.stats["photos"] = stats
            if stats["failed"]:
                run.status = "partial"
        report = pilot_report(run.con, run.run_id, run.platform, run.stats, {}, run.started)
        path = cfg.path("reports", f"pilot_{run.platform}_{run.run_id}.md")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")
        print(f"{run.platform}: разобрано {items['parsed']} из {n}. Отчёт: {path}")
