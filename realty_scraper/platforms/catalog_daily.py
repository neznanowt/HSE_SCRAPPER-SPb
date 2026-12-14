"""Share catalog traversal and durable page checkpoints between Cian and Domclick."""

import hashlib
import logging
from dataclasses import replace
from urllib.parse import urlsplit

from .. import db
from ..browser import FetchError
from ..diagnostics import SITES, issue
from ..models import BlockedError, ParseError
from ..progress import clear_scan
from ..utils import now_msk
from .items import collect_items, store_item
from .pages import access_denied, save_html

log = logging.getLogger("realty")


def fetch_catalog(run, adapter, url, stage, name):
    """Validate a catalog response before handing it to the site parser."""
    # Recommendations may load before the requested listing. Wait for its own ID.
    rule = adapter.SEARCH_READY if stage == "search" else replace(adapter.ITEM_READY, expected_id=name)
    result = run.session.fetch(url, wait_selector=rule)
    denied = access_denied(result)
    if stage == "search" or denied:
        path = run.cfg.path("raw", run.platform, stage, str(run.run_id), name + ".html.gz")
        save_html(path, result.html)
    if denied:
        location = f"выдача, страница {name}" if stage == "search" else "карточка"
        reason = "площадка ограничила доступ или требует проверку"
        if result.status == 429:
            reason = "сайт ограничил частоту запросов. Сделайте перерыв"
        if result.status == 401:
            if "/__qrator/qauth_" in result.html:
                reason = "страница проверки браузера осталась открыта. Доступ не подтверждён"
            else:
                reason = "сайт не подтвердил доступ. Проверьте, требуется ли вход в окне Chrome сборщика"
        message = f"{run.platform} — {location}, HTTP {result.status} — {reason}. Диагностика — {path}"
        db.log_error(run.con, run.run_id, run.platform, stage, url, "blocked", message, result.fetched_at)
        log.debug("%s", message)
        raise BlockedError(f"{location}, HTTP {result.status} — {reason}.")
    if stage == "items" and result.status in (404, 410):
        return result
    if result.status is None or result.status >= 400:
        raise FetchError(f"Ответ HTTP {result.status}")
    if stage == "search" and urlsplit(result.final_url).netloc != urlsplit(adapter.SEARCH).netloc:
        raise ParseError("Выдача перенаправлена на другой сайт")
    return result


def read_item(run, adapter, lid, url):
    result = fetch_catalog(run, adapter, url, "items", lid)
    kind = "not_found" if result.status in (404, 410) else "ok"
    return store_item(run, lid, url, result, kind, adapter.listing_id,
                      lambda page, address: adapter.parse_item(page.html, address))


def crawl_catalog_search(run, adapter, *, standalone_scan=False):
    """Track standalone searches in memory and persist full-run progress in SQLite."""
    con, platform = run.con, run.platform
    url, page, position = adapter.SEARCH, 1, 0
    urls, signatures = set(), set()
    if not standalone_scan:
        with con:
            con.execute("""INSERT OR IGNORE INTO catalog_scans(platform,start_url,next_url)
                           VALUES (?,?,?)""", (platform, url, url))
        cursor = con.execute("SELECT * FROM catalog_scans WHERE platform=?", (platform,)).fetchone()
        if cursor["start_url"] != adapter.SEARCH:
            raise RuntimeError(f"{SITES[platform]} — адрес выдачи изменился. Для нового обхода выберите 1.")
        url, page, position = cursor["next_url"], cursor["next_page"], cursor["position"]
        for old_url, signature in con.execute("SELECT url,signature FROM catalog_pages WHERE platform=?", (platform,)):
            urls.add(old_url)
            signatures.add(signature)
    stats = run.stats["search"] = {"search_pages": 0, "cards": 0, "previous_pages": page - 1,
                                   "reached_last_page": False}
    while url:
        try:
            result = fetch_catalog(run, adapter, url, "search", str(page))
            cards, next_url = adapter.parse_search(result.html, result.final_url, page)
            # A repeated page can arrive under a new URL with its cards in a different order.
            signature = hashlib.sha256("\n".join(sorted({card.listing_id for card in cards})).encode()).hexdigest()
        except (ParseError, FetchError) as exc:
            db.log_error(con, run.run_id, platform, "search", url, type(exc).__name__, str(exc), now_msk())
            log.warning("%s — страница списка %d. %s", SITES[platform], page, issue(type(exc).__name__, exc))
            log.debug("Страница %d — %s", page, exc)
            run.status = "partial"
            return
        loop = url in urls or next_url in urls or signature in signatures or next_url == url
        urls.add(url)
        signatures.add(signature)
        # Commit the cards and the next URL together so a crash cannot skip an unsaved page.
        with con:
            for index, card in enumerate(cards, start=position):
                db.upsert_search_card(con, platform, card, run.run_id, result.fetched_at, index)
            position += len(cards)
            if loop and not standalone_scan:
                clear_scan(con, platform)
            elif not standalone_scan:
                con.execute("INSERT INTO catalog_pages(platform,url,signature) VALUES (?,?,?)",
                            (platform, url, signature))
                con.execute("UPDATE catalog_scans SET next_url=?,next_page=?,position=? WHERE platform=?",
                            (next_url, page + 1, position, platform))
        stats["search_pages"] += 1
        stats["cards"] += len(cards)
        log.info("%s: страница выдачи %d, записано %d ID", platform, page, len(cards))
        if loop:
            log.warning("%s — %s", SITES[platform], issue("pagination_loop"))
            db.log_error(con, run.run_id, platform, "search", url, "pagination_loop",
                         "Повтор страницы выдачи. Следующий запуск проверит каталог с начала", now_msk())
            run.status = "partial"
            return
        page += 1
        url = next_url
    stats["reached_last_page"] = True
    run.search_complete = True


def crawl_catalog_items(run, adapter, mode, *, limit=None, stats=None):
    return collect_items(run, mode, limit, lambda lid, url: read_item(run, adapter, lid, url), stats)
