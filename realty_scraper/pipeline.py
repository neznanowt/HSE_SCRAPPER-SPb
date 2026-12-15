"""Coordinate collection stages, per-platform progress and shared run limits."""

from __future__ import annotations

import gzip
import json
import logging
import os
import sqlite3
import socket
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path
from threading import Event

from . import db, progress
from .browser import BrowserSession, chrome_is_listening, start_chrome
from .config import Config
from .diagnostics import MODES, SITES, STATUSES, explain, outcome
from .models import BlockedError, BrowserUnavailable, CollectionInterrupted, DeadlineReached, ParseError
from .platforms import PLATFORMS, cian, domclick
from .platforms.catalog_daily import crawl_catalog_items, crawl_catalog_search
from .platforms.avito import PLATFORM
from .platforms.avito.crawler import AvitoCrawler
from .platforms.avito.parse_item import parse_item_page
from .platforms.avito.parse_search import parse_search_page
from .platforms.avito.urls import search_url
from .report import pilot_report, print_stats, write_full_report
from .utils import MSK, RunLock, now_msk

log = logging.getLogger("realty")
PILOT_SIZES = {PLATFORM: 500, cian.PLATFORM: 10, domclick.PLATFORM: 3}
CATALOG_ADAPTERS = {cian.PLATFORM: cian.parse, domclick.PLATFORM: domclick.parse}


def setup_logging(log_dir: Path, mode: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("realty")
    logger.setLevel(logging.DEBUG)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fmt.converter = lambda t: datetime.fromtimestamp(t, MSK).timetuple()
    fh = logging.FileHandler(log_dir / f"{now_msk():%Y-%m-%d}_{mode}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    # Keep tracebacks and detailed counters in the file log.
    sh.setLevel(logging.INFO)
    console = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    console.converter = fmt.converter
    sh.setFormatter(console)
    logger.addHandler(fh)
    logger.addHandler(sh)


class Runner:
    """Own one platform run and record its final state even when a stage raises."""

    def __init__(self, cfg: Config, mode: str, need_browser: bool = True, budget_hours: float | None = None,
                 platform: str = PLATFORM, *, grouped: bool = False, cancel_event=None, deadline=None):
        self.cfg, self.mode, self.need_browser = cfg, mode, need_browser
        self.platform = platform
        self.grouped = grouped
        self.cancel_event = cancel_event
        self.deadline = time.monotonic() + budget_hours * 3600 if budget_hours else deadline
        self.stats: dict = {}
        self.status = "ok"
        self.search_complete = None
        self.session = None

    def __enter__(self):
        # The lock lives beside the writable database so it has the same scope as the writer.
        self.lock = nullcontext() if self.grouped else RunLock(self.cfg.db_path.with_suffix(".lock"))
        self.lock.__enter__()
        self.con = None
        try:
            if not self.grouped:
                setup_logging(self.cfg.path("logs"), self.mode)
            self.con = db.connect(self.cfg.db_path)
            self.started = now_msk()
            self.run_id = db.start_run(self.con, self.mode, self.platform, self.started)
        except BaseException:
            if self.con is not None:
                self.con.close()
            self.lock.__exit__(None, None, None)
            raise
        log.info("Запуск №%d — %s, %s", self.run_id, SITES.get(self.platform, self.platform),
                 MODES.get(self.mode, self.mode))
        log.debug("Папка данных — %s", self.cfg.data_path)
        try:
            if self.need_browser:
                self.open_browser()
        except BaseException:  # Release the lock even if Chrome fails to start.
            self.__exit__(*sys.exc_info())
            raise
        return self

    def open_browser(self):
        """Open a tab lazily when a standalone detail queue has work."""
        profile = self.cfg.path(self.cfg.browser.user_data_dir)
        if self.grouped and self.cfg.browser.mode == "launch":
            profile = profile.with_name(f"{profile.name}-{self.platform}")
        session = BrowserSession(self.cfg.browser, self.cfg.pacing, profile, self.deadline)
        if self.platform != PLATFORM or (self.grouped and self.mode in ("daily", "search", "items_new")):
            session.standard_launch = True
        session.cancel_event = self.cancel_event
        self.session = session.__enter__()
        if self.platform == PLATFORM:
            self.crawler = AvitoCrawler(self.cfg, self.session, self.con, self.run_id, self.deadline,
                                        stop_on_block=self.grouped and self.mode in ("daily", "search", "items_new"))

    def avito_search(self, **options):
        # Attach counters before navigation so a blocked request cannot hide earlier progress.
        stats = self.stats["search"] = Counter()
        try:
            self.crawler.crawl_search(stats=stats, **options)
        finally:
            if self.mode in ("daily", "search"):
                self.search_complete = bool(stats.get("complete"))
        return stats

    def close_browser(self):
        if self.session:
            times = getattr(self.session, "html_times", None)
            if times and times["received"]:
                self.stats["html"] = {key: round(value, 3) for key, value in times.items()}
                log.info("%s — получено страниц %d. Загрузка %.2f с, ожидание и чтение HTML %.2f с",
                         self.platform, times["received"], times["navigation_s"], times["content_s"])
            self.session.__exit__(None, None, None)
            self.session = None

    def __exit__(self, et, ev, tb):
        if et is None:
            status = self.status
        elif issubclass(et, BlockedError):
            status = "blocked"
            log.error("%s — сбор остановлен. %s", SITES.get(self.platform, self.platform), ev)
        elif issubclass(et, KeyboardInterrupt):
            status = "interrupted"
            log.warning("Сбор остановлен пользователем.")
        elif issubclass(et, CollectionInterrupted):
            status = "interrupted"
            log.warning("%s — %s", SITES.get(self.platform, self.platform), ev)
        elif issubclass(et, BrowserUnavailable):
            status = "error"
            log.error("%s — %s", SITES.get(self.platform, self.platform), ev)
        else:
            status = "error"
            log.error("%s — %s Журнал — %s", SITES.get(self.platform, self.platform), explain(ev),
                      self.cfg.path("logs"))
            log.debug("Исключение в запуске №%d", self.run_id, exc_info=(et, ev, tb))
        try:
            self.close_browser()
        finally:
            try:
                db.finish_run(self.con, self.run_id, status, now_msk(), self.stats, self.search_complete)
                reason = outcome(self.stats) if status == "partial" else ""
                log.info("%s — запуск №%d, %s. %s", SITES.get(self.platform, self.platform), self.run_id,
                         STATUSES.get(status, status), reason)
                log.debug("Запуск №%d — %s", self.run_id, json.dumps(self.stats, ensure_ascii=False, default=str))
            finally:
                self.con.close()
                try:
                    if not self.grouped:
                        _copy_db(self.cfg)
                finally:
                    self.lock.__exit__(None, None, None)
        self.final_status = status
        return False


def _copy_db(cfg: Config):
    dest = cfg.db_copy_path
    if not dest:
        return
    try:
        db.copy_db(cfg.db_path, dest)
        log.info("Копия базы: %s", dest)
    except Exception as e:  # noqa: BLE001
        log.warning("Не удалось скопировать базу в %s: %s", dest, e)


def _partial(*stage_stats) -> bool:
    return any(s.get("stopped_by_deadline") or s.get("stopped") == "DeadlineReached"
               or s.get("failed") or s.get("parse_error")
               for s in stage_stats if isinstance(s, dict))


def run_pilot(cfg: Config, n: int = 500, photos: bool = True, *, grouped: bool = False) -> Path:
    with Runner(cfg, "pilot", grouped=grouped) as r:
        t0 = time.monotonic()
        r.avito_search(max_cards=n, sliced=False)
        r.stats["items"] = r.crawler.crawl_items("run_all" if grouped else "run", limit=n)
        r.close_browser()
        r.stats["fetch_elapsed_s"] = round(time.monotonic() - t0)
        if photos:
            listing_ids = None
            if grouped:
                listing_ids = [row[0] for row in r.con.execute(
                    "SELECT listing_id FROM observations WHERE platform=? AND source='item' AND run_id=?",
                    (PLATFORM, r.run_id))]
            from .photos import download_pending
            r.stats["photos"] = download_pending(r.con, cfg, PLATFORM, r.run_id,
                                                deadline=r.deadline, listing_ids=listing_ids)
        if _partial(r.stats["items"], r.stats.get("photos")) or (grouped and r.stats["items"].get("parsed", 0) < n):
            r.status = "partial"
        text = pilot_report(r.con, r.run_id, PLATFORM, r.stats, r.crawler.timings, r.started)
        name = f"pilot_avito_{r.run_id}.md" if grouped else f"pilot_{r.started:%Y%m%d_%H%M}.md"
        out = cfg.path("reports", name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        log.info("Отчёт по пилоту: %s", out)
        if not os.environ.get("REALTY_NOTEBOOK"):
            print(text)
    return out


def run_platform_pilot(cfg: Config, platform: str, n: int, photos: bool, *, grouped: bool = False):
    if platform == PLATFORM:
        return run_pilot(cfg, n, photos, grouped=grouped)
    adapter = {cian.PLATFORM: cian, domclick.PLATFORM: domclick}[platform]
    return adapter.run_pilot(cfg, n, photos, grouped=grouped)


def run_collection(cfg: Config, platforms: list[str], n: int, photos: bool) -> dict[str, str]:
    return _run_parallel(cfg, platforms, "collect", run_platform_pilot, n=n, photos=photos)


def run_daily_all(cfg, platforms, budget_hours, photos, *, start="auto"):
    # All stages and platforms share one deadline, including time spent waiting for Chrome.
    deadline = time.monotonic() + budget_hours * 3600 if budget_hours else None
    return _run_parallel(cfg, platforms, "daily_all", _platform_daily, start=start, deadline=deadline, photos=photos)


def run_search_all(cfg, platforms):
    return _run_parallel(cfg, platforms, "search_all", _platform_search)


def run_items_all(cfg, platforms):
    return _run_parallel(cfg, platforms, "items_all", _platform_items)


def run_photos_all(cfg, platforms):
    return _run_parallel(cfg, platforms, "photos_all", _platform_photos)


def _search(run, *, standalone_scan=False):
    run.search_complete = False
    if run.platform == PLATFORM:
        resume = not standalone_scan and bool(run.con.execute(
            "SELECT 1 FROM avito_search_checkpoint WHERE id=1").fetchone())
        stats = run.avito_search(sliced=True, resume=resume, standalone_scan=standalone_scan,
                                 keep_checkpoint=not standalone_scan)
        # A search spanning multiple runs cannot establish which listings disappeared.
        if run.search_complete and not resume and not standalone_scan:
            started = datetime.fromisoformat(stats["started_at"])
            stats["marked_missing"] = db.mark_missing(run.con, PLATFORM, started, now_msk())
    else:
        crawl_catalog_search(run, CATALOG_ADAPTERS[run.platform], standalone_scan=standalone_scan)
    if not run.search_complete:
        run.status = "partial"


def _platform_search(cfg, platform, *, grouped, cancel_event):
    """Run a standalone search without advancing any full-collection checkpoint."""
    with Runner(cfg, "search", platform=platform, grouped=grouped, cancel_event=cancel_event) as run:
        _search(run, standalone_scan=True)


def _items(run, mode, limit, *, key):
    # Keep partial counts if access is interrupted in the middle of a batch.
    stats = run.stats[key] = {}
    if run.platform == PLATFORM:
        run.crawler.crawl_items(mode, limit, stats=stats)
    else:
        crawl_catalog_items(run, CATALOG_ADAPTERS[run.platform], mode, limit=limit, stats=stats)
    if _partial(stats):
        run.status = "partial"
    return stats


def _daily_items(run):
    a = run.cfg.avito
    plan = (("new", None), ("refresh", None))
    if run.platform == PLATFORM:
        plan = (("new", a.max_new_items_per_run), ("verify", a.max_verify_per_run),
                ("refresh", a.max_refresh_per_run))
    for mode, limit in plan:
        stats = _items(run, mode, limit, key=f"items_{mode}")
        if stats.get("stopped_by_deadline"):
            raise DeadlineReached()
        # A full batch may still leave eligible listings for the next run.
        if limit and stats["selected"] == limit and db.select_items(
                run.con, run.platform, mode, 1, now_msk(), a.refresh_after_days):
            stats["more_pending"] = True
            run.status = "partial"


def _photo_options(platform):
    if platform == PLATFORM:
        return {}
    return {"referer": CATALOG_ADAPTERS[platform].ORIGIN + "/"}


def _platform_daily(cfg, platform, deadline, photos, *, grouped, cancel_event, stage):
    """Advance each platform independently as its stages finish."""
    with Runner(cfg, "daily", platform=platform, grouped=grouped, cancel_event=cancel_event,
                need_browser=stage != "photos", deadline=deadline) as run:
        log.info("%s — начинаю с этапа «%s»", SITES[platform], progress.STAGES[stage])
        run.stats["start_stage"] = stage
        t0 = time.monotonic()
        try:
            if stage == "search":
                _search(run)
                if run.stats["search"].get("stopped") == "DeadlineReached":
                    raise DeadlineReached()
                if run.search_complete:
                    progress.advance(run.con, platform, "items")
            if stage != "photos":
                _daily_items(run)
                # Available files can be downloaded now, but resume must return to the first unfinished stage.
                if run.status == "ok" and photos:
                    progress.advance(run.con, platform, "photos")
        except DeadlineReached:
            run.status = "partial"
            run.stats["stopped_by_deadline"] = True
            return
        finally:
            run.stats["fetch_elapsed_s"] = round(time.monotonic() - t0)
        run.close_browser()
        if photos:
            stats = run.stats["photos"] = {}
            from .photos import download_pending
            download_pending(run.con, cfg, platform, run.run_id, deadline=deadline, stop_on_block=True,
                             cancel_event=cancel_event, stats=stats, **_photo_options(platform))
            if _partial(stats) or db.photos_pending(run.con, platform, 1, cfg.photos.max_attempts):
                run.status = "partial"
        if run.status == "ok" and (photos or stage != "photos"):
            progress.advance(run.con, platform, None)


def _run_parallel(cfg, platforms, log_name, worker, *, start=None, **options):
    with RunLock(cfg.db_path.with_suffix(".lock")):
        setup_logging(cfg.path("logs"), log_name)
        log.info("Папка данных — %s", cfg.data_path)
        with closing(db.connect(cfg.db_path)) as con:
            # Holding the shared lock proves that earlier local workers are no longer running.
            with con:
                con.execute("UPDATE runs SET status='interrupted' WHERE status='running' AND host=?",
                            (socket.gethostname(),))
            previous = con.execute("SELECT COALESCE(MAX(run_id), 0) FROM runs").fetchone()[0]
            stages = {}
            if start is not None:
                stages = progress.prepare(con, platforms, start)
                platforms = list(stages)
                if not platforms:
                    return {}
            browser = cfg.browser
            need_browser = log_name != "photos_all" and any(stages.get(p) != "photos" for p in platforms)
            if (need_browser and browser.mode == "connect" and browser.auto_start_chrome
                    and not chrome_is_listening(browser.cdp_url)):
                try:
                    start_chrome(browser)
                except BrowserUnavailable as exc:
                    # No worker exists yet to record a shared browser startup failure.
                    log.debug("Chrome не запустился — %s", exc)
                    raise
            statuses = {}
            cancel_event = Event()
            if log_name in ("daily_all", "search_all", "items_all", "photos_all"):
                options["cancel_event"] = cancel_event
            with ThreadPoolExecutor(max_workers=len(platforms), thread_name_prefix="collector") as pool:
                jobs = {}
                for platform in platforms:
                    extra = {"stage": stages[platform]} if stages else {}
                    jobs[platform] = pool.submit(worker, cfg, platform, grouped=True, **options, **extra)
                try:
                    for platform, job in jobs.items():
                        failure = None
                        try:
                            job.result()
                        except Exception as exc:
                            # Avoid repeating a failure already reported by the worker.
                            failure = exc
                            log.debug("Остановка потока %s", platform, exc_info=True)
                        row = con.execute(
                            "SELECT status FROM runs WHERE platform=? AND run_id>? ORDER BY run_id DESC LIMIT 1",
                            (platform, previous)).fetchone()
                        if failure and (row is None or row["status"] not in ("blocked", "interrupted", "error")):
                            log.error("%s — %s", SITES.get(platform, platform), explain(failure))
                            statuses[platform] = "error"
                        else:
                            statuses[platform] = row["status"] if row is not None else "error"
                except KeyboardInterrupt:
                    cancel_event.set()
                    raise
        _copy_db(cfg)
    return statuses


def run_daily(cfg: Config, budget_hours: float | None = 7.0, photos: bool = True, *,
              resume_search: bool | None = False, grouped: bool = False, cancel_event=None):
    with Runner(cfg, "daily", budget_hours=budget_hours, grouped=grouped, cancel_event=cancel_event) as r:
        if resume_search is None:
            resume_search = bool(r.con.execute("SELECT 1 FROM avito_search_checkpoint WHERE id=1").fetchone())
        t0 = time.monotonic()
        s = r.avito_search(sliced=True, resume=resume_search)
        if r.search_complete and not resume_search:
            started = datetime.fromisoformat(s["started_at"])
            s["marked_missing"] = db.mark_missing(r.con, PLATFORM, started, now_msk())
        elif not r.search_complete:
            r.status = "partial"
            log.warning("Выдача обойдена не полностью — пропавшие объявления не помечаются")
        try:
            _daily_items(r)
        except DeadlineReached:
            r.status = "partial"
            r.stats["stopped_by_deadline"] = True
            r.stats["fetch_elapsed_s"] = round(time.monotonic() - t0)
            return
        r.close_browser()
        r.stats["fetch_elapsed_s"] = round(time.monotonic() - t0)
        if photos:
            photo_stats = r.stats["photos"] = {}
            from .photos import download_pending
            download_pending(r.con, cfg, PLATFORM, r.run_id, deadline=r.deadline,
                             stop_on_block=grouped, cancel_event=cancel_event, stats=photo_stats)
        if _partial(*r.stats.values()):
            r.status = "partial"


def run_search(cfg: Config, max_cards: int | None, sliced: bool, *, resume: bool = False):
    with Runner(cfg, "search") as r:
        r.avito_search(max_cards=max_cards, sliced=sliced, resume=resume)
        if max_cards is None and not r.search_complete:
            r.status = "partial"


def run_items(cfg: Config, mode: str, limit: int | None, *, platform: str = PLATFORM):
    return _platform_items(cfg, platform, mode=mode, limit=limit)


def _platform_items(cfg, platform, *, mode="new", limit=None, grouped=False, cancel_event=None):
    # A grouped stage shares the run lock and leaves full-collection checkpoints untouched.
    with Runner(cfg, f"items_{mode}", platform=platform, need_browser=False,
                grouped=grouped, cancel_event=cancel_event) as r:
        if mode == "new" and not db.select_items(r.con, platform, mode, 1, now_msk()):
            r.stats["items"] = {"selected": 0}
            log.info("%s — нет новых карточек. Для сбора списка объявлений выберите пункт 3.", SITES[platform])
            return
        r.open_browser()
        _items(r, mode, limit, key="items")


def run_photos(cfg: Config, limit: int | None, listing_ids=None, *, platform: str = PLATFORM):
    return _platform_photos(cfg, platform, limit=limit, listing_ids=listing_ids)


def _platform_photos(cfg, platform, *, limit=None, listing_ids=None, grouped=False, cancel_event=None):
    with Runner(cfg, "photos", need_browser=False, platform=platform,
                grouped=grouped, cancel_event=cancel_event) as r:
        stats = r.stats["photos"] = {}
        from .photos import download_pending
        download_pending(r.con, cfg, platform, r.run_id, limit=limit, listing_ids=listing_ids,
                         stop_on_block=True, cancel_event=cancel_event, stats=stats,
                         **_photo_options(platform))
        if not stats.get("pending"):
            log.info("%s — файлов в очереди нет. Проверьте разбор карточек и число попыток в пункте 13.",
                     SITES[platform])
        if _partial(stats) or (not limit and db.photos_pending(r.con, platform, 1, cfg.photos.max_attempts, listing_ids)):
            r.status = "partial"


def run_probe(cfg: Config):
    """Check search, price filtering and one listing without saving listing data."""
    a = cfg.avito
    with Runner(cfg, "probe") as r:
        res, kind = r.crawler.get(search_url(a), "search")
        print(f"Выдача: {kind}, HTTP {res.status if res else '—'}, «{res.title if res else ''}»")
        if kind != "ok":
            return
        sp = parse_search_page(res.html, a.base_url, a.region_slug)
        print(f"  объявлений в запросе: {sp.total_count}; карточек на странице: {len(sp.cards)}; "
              f"чужих отброшено: {sp.foreign_skipped}; следующая страница: {sp.has_next}")
        for c in sp.cards[:3]:
            print(f"  · {c.listing_id} | {c.price} ₽ | {c.title} | {c.date_label}")
        res2, kind2 = r.crawler.get(search_url(a, pmax=5_000_000), "search")
        if kind2 == "ok":
            sp2 = parse_search_page(res2.html, a.base_url, a.region_slug)
            ok = sp2.total_count is not None and sp.total_count and sp2.total_count < sp.total_count
            print(f"Фильтр по цене (до 5 млн): {sp2.total_count} объявлений — "
                  f"{'работает, нарезка по цене возможна' if ok else 'НЕ РАБОТАЕТ, проверьте параметры pmin/pmax'}")
        if not sp.cards:
            return
        res3, kind3 = r.crawler.get(sp.cards[0].url, "item")
        print(f"Карточка: {kind3}, HTTP {res3.status if res3 else '—'}")
        if kind3 != "ok":
            return
        try:
            item = parse_item_page(res3.html, res3.fetched_at, a.base_url, cfg.seller_hash_salt, a.image_sizes)
        except ParseError as e:
            print(f"  ОШИБКА разбора: {e}")
            return
        L = item.listing
        print(f"  источник: {item.source}; статус: {item.status}; фото: {L.get('photo_count')}")
        for k in ("listing_id", "title", "price", "area_total", "rooms", "floor", "floors_total", "renovation",
                  "house_type", "build_year", "address", "lat", "lon", "metro_name", "seller_type",
                  "views_total", "date_label", "house_id"):
            print(f"  {k:15} {L.get(k)}")
        empty = [k for k, v in L.items() if v in (None, "") and not k.endswith("_json")]
        print(f"  пустые поля: {', '.join(sorted(empty)) or 'нет'}")


def run_reparse(cfg: Config):
    """Reparse the most recent saved HTML for each listing without network requests."""
    with Runner(cfg, "reparse", need_browser=False) as r:
        files = sorted(cfg.path("raw", PLATFORM, "items").glob("*/*.html.gz"))
        latest: dict[str, Path] = {}
        for f in files:  # Date-ordered paths let later snapshots replace older ones for the same ID.
            latest[f.name.split(".")[0]] = f
        st = {"files": len(latest), "parsed": 0, "errors": 0}
        for f in latest.values():
            fetched_at = datetime.fromtimestamp(f.stat().st_mtime, MSK)
            try:
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    item = parse_item_page(fh.read(), fetched_at, cfg.avito.base_url,
                                           cfg.seller_hash_salt, cfg.avito.image_sizes)
            except (ParseError, OSError) as e:
                db.log_error(r.con, r.run_id, PLATFORM, "reparse", str(f), "parse_error", str(e), now_msk())
                st["errors"] += 1
                continue
            db.upsert_item(r.con, PLATFORM, item, r.run_id, fetched_at,
                           str(f.relative_to(cfg.data_path)), record_observation=False)
            st["parsed"] += 1
        r.stats["reparse"] = st
        print(st)


def backup_db(cfg: Config, keep: int = 14) -> Path:
    """Create a consistent SQLite backup and retain the most recent copies."""
    dest_dir = cfg.path("backup")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"realty_{now_msk():%Y%m%d_%H%M}.sqlite"
    src = db.connect(cfg.db_path)
    out = sqlite3.connect(dest)
    with out:
        src.backup(out)
    out.close()
    src.close()
    for old in sorted(dest_dir.glob("realty_*.sqlite"))[:-keep]:
        old.unlink()
    print(f"Резервная копия: {dest}")
    return dest


def export_csv(cfg: Config, out_dir: Path):
    """Write listings and current media references as UTF-8 CSV files for Excel."""
    for path, n in db.export_tables(cfg.db_path, out_dir):
        print(f"{path}: {n} строк")
