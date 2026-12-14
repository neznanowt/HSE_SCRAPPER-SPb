"""Crawl Avito price ranges and retain page-level progress across interrupted runs."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter
from pathlib import Path

from ... import db
from ...browser import BrowserSession, FetchError
from ...config import Config
from ...diagnostics import STAGES, issue
from ...models import BlockedError, DeadlineReached, FetchResult, PageReady, ParseError, SearchCard, SearchPage
from ...utils import now_msk
from ..html import document, text
from ..items import collect_items, store_item
from ..pages import access_denied, save_html
from . import PLATFORM
from .parse_item import HYDRATION_MARK, parse_item_page
from .parse_search import EMPTY_MARKERS, parse_search_page
from .urls import id_from_url, search_url

log = logging.getLogger("realty")

SEARCH_READY = PageReady('[data-marker="item"][data-item-id], [data-marker="search-results/empty"]',
                         ("AggregateOffer",))
ITEM_READY = PageReady('[data-marker="item-view/item-id"], [data-marker="item-view/item-price"]',
                       (HYDRATION_MARK,))

BLOCK_PHRASES = (
    "доступ ограничен", "доступ временно ограничен", "проблема с ip",
    "подтвердите, что запросы отправляли вы", "вы робот", "captcha-container",
)


CLOSED_ITEM_MESSAGES = (
    "Объявление закрыто", "Объявление истекло", "Пользователь его удалил",
)


def _is_closed_item_page(html: str) -> bool:
    if not any(message in html for message in CLOSED_ITEM_MESSAGES):
        return False

    heading = document(html).find(".//h1")
    if text(heading) != "Объявление не посмотреть":
        return False

    message = text(next(heading.itersiblings(tag="p"), None))
    return (message or "").rstrip(".") in CLOSED_ITEM_MESSAGES


def classify_page(res: FetchResult, expect: str) -> str:
    """Distinguish empty search results, removed listings and access checks before parsing."""
    html = res.html
    if access_denied(res):
        return "blocked"
    if expect == "item":
        if res.status in (404, 410):
            return "not_found"
        if res.status in (None, 200):
            if (res.title or "").strip().casefold() == "ошибка 404. страница не найдена":
                return "not_found"
            if _is_closed_item_page(html):
                return "closed"
        has_content = HYDRATION_MARK in html or 'data-marker="item-view/' in html
    else:
        has_content = 'data-marker="item"' in html or 'data-marker="page-title/count"' in html or "AggregateOffer" in html
    if has_content and (res.status or 200) < 400:
        return "ok"
    low = (res.title or "").lower() + " " + html[:300_000].lower()
    if any(p in low for p in BLOCK_PHRASES):
        return "blocked"
    if expect == "search" and any(p in low for p in EMPTY_MARKERS):
        return "empty"
    return "unexpected"


class StopCrawl(Exception):
    pass


class AvitoCrawler:
    platform = PLATFORM

    def __init__(self, cfg: Config, session: BrowserSession, con, run_id: int, deadline: float | None = None,
                 *, stop_on_block: bool = False):
        self.cfg = cfg
        self.acfg = cfg.avito
        self.session = session
        self.con = con
        self.run_id = run_id
        self.deadline = deadline
        self.stop_on_block = stop_on_block
        self.timings = {"search": [], "item": []}

    def _err(self, stage, url, kind, msg):
        log.warning("Авито — %s. %s", STAGES.get(stage, stage), issue(kind, msg))
        log.debug("Авито — %s, %s — %s", stage, kind, msg)
        db.log_error(self.con, self.run_id, PLATFORM, stage, url, kind, msg, now_msk())

    def _debug_dump(self, res: FetchResult, tag: str) -> Path:
        p = self.cfg.path("debug", f"{now_msk():%Y%m%d_%H%M%S}_{tag}.html.gz")
        save_html(p, res.html)
        return p

    def get(self, url: str, expect: str) -> tuple[FetchResult | None, str]:
        pc = self.cfg.pacing
        blocks = 0
        wait_sel = SEARCH_READY if expect == "search" else ITEM_READY
        while True:
            try:
                res = self.session.fetch(url, wait_selector=wait_sel)
            except FetchError as e:
                self._err(expect, url, "fetch_error", str(e))
                return None, "fetch_error"
            self.timings[expect].append(res.elapsed_s)
            kind = classify_page(res, expect)
            if kind in ("ok", "empty", "not_found", "closed"):
                return res, kind
            if kind == "unexpected":
                dump = self._debug_dump(res, f"unexpected_{expect}")
                self._err(expect, url, "unexpected_page", f"status={res.status} title={res.title!r} saved={dump.name}")
                return res, kind
            blocks += 1
            shot = self.cfg.path("debug", f"{now_msk():%Y%m%d_%H%M%S}_blocked.png")
            self.session.screenshot(shot)
            self._err(expect, url, "blocked", f"status={res.status} title={res.title!r} screenshot={shot.name}")
            if self.stop_on_block:
                raise BlockedError(f"Авито ограничил доступ (HTTP {res.status})")
            # Only an operator can complete an interactive check in the visible browser.
            operator = self.session.interactive and (pc.wait_for_operator or self.cfg.browser.mode == "connect")
            if operator and self._wait_for_operator(expect):
                continue
            if blocks > pc.max_block_retries:
                raise BlockedError(f"Авито блокирует запросы ({blocks} раз подряд): {res.title!r}")
            if not operator:  # Waiting for the operator already provided a pause.
                log.warning("Пауза %.0f с после блокировки", pc.block_pause_s)
                self.session.sleep(pc.block_pause_s)

    def _wait_for_operator(self, expect: str) -> bool:
        wait = self.cfg.pacing.operator_wait_max_s
        self.session.bring_to_front()
        print("\a", end="", flush=True)
        log.warning("Авито показал проверку или ограничил доступ. Если в окне Chrome есть проверка «я не робот» — "
                    "пройдите её, сбор продолжится сам. Если просто «Доступ ограничен», ничего делать не нужно: "
                    "жду до %.0f мин и пробую снова.", wait / 60)
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if self.deadline is not None and time.monotonic() > self.deadline:
                raise DeadlineReached()
            time.sleep(5)
            html, title = self.session.current_html()
            fake = FetchResult("", "", 200, html, title, now_msk(), 0)
            if classify_page(fake, expect) == "ok":
                log.info("Проверка пройдена, продолжаю")
                return True
        return False

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise DeadlineReached()

    def crawl_search(self, max_cards: int | None = None, sliced: bool = True, *, resume: bool = False,
                     stats: Counter | None = None, standalone_scan: bool = False,
                     keep_checkpoint: bool = False) -> dict:
        """Partition the search by price and checkpoint completed pages for an explicit resume."""
        st = stats if stats is not None else Counter()
        st["complete"] = False
        st["started_at"] = now_msk().isoformat(timespec="seconds")
        self._seen: set[str] = set()
        self._max_cards = max_cards
        self._complete = True
        self._save_pages = sliced and max_cards is None and not standalone_scan
        self._resume_pages = resume and self._save_pages
        if resume and (not sliced or max_cards is not None):
            raise ValueError("Возобновить можно только полный поиск с разбивкой по цене")
        # An independent search must not overwrite progress from a full run.
        if self._save_pages:
            self._start_checkpoint(resume)
        a = self.acfg
        lo, hi = (a.price_min, a.price_max) if sliced else (None, None)
        try:
            first = self._search_page(lo, hi, 1, st)
            if first is not None:
                if first.total_count is not None:
                    st["total_in_query"] = first.total_count
                self._crawl_range(lo, hi, first, st, depth=0, sliced=sliced)
            else:
                self._complete = False
        except (StopCrawl, DeadlineReached) as e:
            self._complete = False
            st["stopped"] = type(e).__name__
        else:
            st["complete"] = self._complete and max_cards is None
        finally:
            st["unique_cards"] = len(self._seen)
        # A full run clears pages atomically when it enters the detail stage.
        if st["complete"] and self._save_pages and not keep_checkpoint:
            with self.con:
                db.clear_avito_search(self.con)
        return dict(st)

    def _start_checkpoint(self, resume: bool):
        a = self.acfg
        filters = [a.base_url, a.search_path, a.region_slug, a.sort, a.price_min, a.price_max,
                   a.slice_threshold, a.min_slice_width, a.max_pages_per_query]
        settings = json.dumps(["catalog-v3", *filters])
        if resume:
            row = self.con.execute("SELECT settings, pages_json FROM avito_search_checkpoint WHERE id=1").fetchone()
            if not row:
                raise RuntimeError("Нет незавершённого полного обхода Авито")
            if row["settings"] == settings:
                return
            if row["settings"] == json.dumps(["catalog-v2", *filters]):
                # Migrate saved pages and their format marker in one transaction.
                with self.con:
                    for key, payload in json.loads(row["pages_json"]).items():
                        lo, hi, page = map(int, key.split(":"))
                        self._save_page(lo, hi, page, payload)
                    self.con.execute("UPDATE avito_search_checkpoint SET settings=?, pages_json='{}' WHERE id=1",
                                     (settings,))
                return
            if row["settings"] != json.dumps(filters):
                raise RuntimeError("Настройки выдачи изменились. Верните прежние настройки для продолжения "
                                   "или выберите 1 для нового полного обхода.")
            log.info("Правила отбора Авито обновились. Перечитываю страницы прежнего незавершённого обхода.")
        with self.con:
            db.clear_avito_search(self.con)
            self.con.execute("INSERT INTO avito_search_checkpoint VALUES (1, ?, '{}')", (settings,))

    def _save_page(self, lo, hi, page, payload):
        # Save just this page in the same transaction as its listings.
        self.con.execute("INSERT OR REPLACE INTO avito_search_pages VALUES (?,?,?,?)",
                         (lo, hi, page, json.dumps(payload, separators=(",", ":"))))

    def _reset_range(self, lo, hi, *, descendants: bool = False):
        if not self._save_pages:
            return
        where = "price_min>=? AND price_max<=?" if descendants else "price_min=? AND price_max=?"
        with self.con:
            self.con.execute("DELETE FROM avito_search_pages WHERE " + where, (lo, hi))

    def _search_page(self, lo, hi, page, st):
        self._check_deadline()
        if self._resume_pages:
            row = self.con.execute("SELECT payload FROM avito_search_pages "
                                   "WHERE price_min=? AND price_max=? AND page=?", (lo, hi, page)).fetchone()
            if row:
                total, ids, has_next, foreign, empty = json.loads(row[0])
                self._seen.update(ids)
                st["resumed_pages"] += 1
                return SearchPage(total, [SearchCard(lid, "") for lid in ids], has_next, foreign, empty)

        url = search_url(self.acfg, page=page, pmin=lo, pmax=hi)
        res, kind = self.get(url, "search")
        st["search_pages"] += 1
        if kind == "empty":
            sp = SearchPage(total_count=0, cards=[], has_next=False, empty=True)
        elif kind == "ok":
            if self.acfg.save_raw_search:
                p = self.cfg.path("raw", PLATFORM, "search", f"{res.fetched_at:%Y-%m-%d}",
                                  f"{res.fetched_at:%H%M%S}_p{page}_{lo}_{hi}.html.gz")
                save_html(p, res.html)
            sp = parse_search_page(res.html, self.acfg.base_url, self.acfg.region_slug)
        else:
            self._complete = False
            st["search_failed"] += 1
            return None
        st["foreign_skipped"] += sp.foreign_skipped
        if not sp.cards and sp.total_count == 0 and not sp.has_next:
            sp.empty = True
        if not sp.cards and not sp.empty:
            self._err("search", url, "no_cards", f"total={sp.total_count}")
            self._complete = False
            st["search_failed"] += 1
            return None
        if hi is not None and any(card.price is not None and not lo <= card.price <= hi for card in sp.cards):
            self._err("search", url, "price_out_of_range", "Выдача содержит цену за границами запроса")
            self._complete = False
            st["search_failed"] += 1
            return None
        ids = [card.listing_id for card in sp.cards]
        with self.con:
            for i, card in enumerate(sp.cards):
                db.upsert_search_card(self.con, PLATFORM, card, self.run_id, res.fetched_at, (page - 1) * 60 + i)
            if self._save_pages:
                self._save_page(lo, hi, page, (sp.total_count, ids, sp.has_next, sp.foreign_skipped, sp.empty))
        new = len(self._seen)
        self._seen.update(ids)
        st["cards"] += len(self._seen) - new
        log.info("Выдача [%s:%s] стр.%d: %d карточек (всего в запросе %s, уникальных %d)",
                 lo, hi, page, len(ids), sp.total_count, len(self._seen))
        if self._max_cards and len(self._seen) >= self._max_cards:
            if page == 1 and sp.total_count is not None:
                st["total_in_query"] = sp.total_count
            raise StopCrawl()
        return sp

    def _crawl_range(self, lo, hi, first, st, depth: int, sliced: bool):
        a = self.acfg
        total = first.total_count or 0
        if sliced and total > a.slice_threshold and hi - lo > a.min_slice_width and depth < 24:
            mid = self._split(lo, hi)
            left = self._search_page(lo, mid, 1, st)
            right = self._search_page(mid + 1, hi, 1, st)
            if left is not None and right is not None:
                child_total = (left.total_count or 0) + (right.total_count or 0)
                if child_total > 1.5 * total + 50 or child_total < total - max(2, total // 100):
                    self._err("search", search_url(a, 1, lo, hi), "slice_count_mismatch",
                              f"parent={total} left={left.total_count} right={right.total_count}")
                    self._complete = False
                    self._reset_range(lo, hi, descendants=True)
                    return
            left_ids = self._crawl_range(lo, mid, left, st, depth + 1, sliced) if left is not None else None
            right_ids = self._crawl_range(mid + 1, hi, right, st, depth + 1, sliced) if right is not None else None
            if left_ids is None or right_ids is None:
                return None
            # Matching counts alone can hide a missing ID offset by a duplicate in the other half.
            combined = left_ids | right_ids
            if (len(combined) != total or not left_ids.isdisjoint(right_ids)
                    or any(card.listing_id not in combined for card in first.cards)):
                self._err("search", search_url(a, 1, lo, hi), "slice_id_mismatch",
                          f"ожидалось={total} уникальных={len(combined)} слева={len(left_ids)} справа={len(right_ids)}")
                self._complete = False
                self._reset_range(lo, hi, descendants=True)
                return None
            return combined
        return self._crawl_pages(lo, hi, first, st)

    def _crawl_pages(self, lo, hi, first, st):
        a = self.acfg
        total = first.total_count
        page = 1
        cards = {card.listing_id for card in first.cards}
        foreign = first.foreign_skipped
        last = first
        failed = False
        count_changed = False
        while last.has_next and page < a.max_pages_per_query:
            next_page = self._search_page(lo, hi, page + 1, st)
            if next_page is None:
                failed = True
                break
            page += 1
            if next_page.cards and next_page.total_count != total:
                count_changed = True
            fresh = {card.listing_id for card in next_page.cards} - cards
            cards.update(fresh)
            foreign += next_page.foreign_skipped
            last = next_page
            if not fresh:
                break
        complete = not failed and not count_changed and not last.has_next and len(cards) == total
        if not complete and self._max_cards is None:
            self._complete = False
            if not failed:
                self._err("search", search_url(a, page, lo, hi), "slice_incomplete",
                          f"ожидалось={total} уникальных={len(cards)} чужих={foreign} страниц={page} "
                          f"изменился_счётчик={count_changed}")
                self._reset_range(lo, hi)
        db.log_slice(self.con, self.run_id, PLATFORM, lo, hi, total, page, len(cards), complete=complete)
        return cards if complete else None

    @staticmethod
    def _split(lo: int, hi: int) -> int:
        base = max(lo, 1_000_000)
        mid = int(math.sqrt(base * hi)) if hi > base else (lo + hi) // 2
        if not lo < mid < hi:
            mid = (lo + hi) // 2
        return int(round(mid, -4)) if hi - lo > 100_000 else mid

    def _parse_item(self, result, url):
        return parse_item_page(result.html, result.fetched_at, self.acfg.base_url,
                               self.cfg.seller_hash_salt, self.acfg.image_sizes)

    def _read_item(self, lid, url):
        result, kind = self.get(url, "item")
        return store_item(self, lid, url, result, kind, id_from_url, self._parse_item)

    def crawl_items(self, mode: str, limit: int | None = None, *, stats=None) -> dict:
        return collect_items(self, mode, limit, self._read_item, stats)
