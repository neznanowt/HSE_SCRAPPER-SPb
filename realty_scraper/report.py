"""Summarize field coverage, downloads and timing from recorded collection runs."""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import db, progress
from .config import Config
from .diagnostics import MODES, SITES, STAGES, STATUSES, issue, outcome
from .platforms import PLATFORMS
from .utils import now_msk

KEY_FIELDS = [
    ("price", "Цена"), ("area_total", "Общая площадь"), ("rooms_any", "Комнаты (или студия)"),
    ("floor", "Этаж"), ("floors_total", "Этажность"), ("area_kitchen", "Площадь кухни"),
    ("area_living", "Жилая площадь"), ("ceiling_height", "Высота потолков"), ("bathroom", "Санузел"),
    ("balcony", "Балкон/лоджия"), ("renovation", "Поле «ремонт»"), ("house_type", "Тип дома"),
    ("build_year", "Год постройки"), ("house_series", "Серия дома"), ("lat", "Координаты"),
    ("address", "Адрес"), ("metro_name", "Метро"), ("house_id", "ID дома на площадке"),
    ("seller_type", "Тип продавца"), ("description", "Описание"), ("views_total", "Просмотры"),
    ("has_photos", "Есть ссылки на фото"),
]
FETCH_MODES = ("pilot", "daily", "search", "items_new", "items_refresh", "items_verify")


def _pct(n, d):
    return f"{100 * n / d:.0f}%" if d else "—"


def _top(counter, total):
    return ", ".join(f"{v} ({_pct(n, total)})" for v, n in counter.most_common(8))


def _filled(r, f):
    if f == "rooms_any":
        return r["rooms"] is not None or bool(r["is_studio"]) or bool(r["is_free_layout"])
    if f == "has_photos":
        return (r["photo_count"] or 0) > 0
    return r[f] not in (None, "")


def _summarize(rows):
    """Scan rows once and keep just the gallery counts needed to compute the median."""
    filled, flags = Counter(), Counter()
    distributions = {key: Counter() for key in ("renovation", "seller_type", "house_type", "bathroom")}
    counts = []
    for row in rows:
        for field, _ in KEY_FIELDS:
            if _filled(row, field):
                filled[field] += 1
        for field, values in distributions.items():
            values[row[field] or "— нет —"] += 1
        for field in ("is_apartments", "is_share", "is_development"):
            flags[field] += bool(row[field])
        flags["layouts"] += row["layout_count"] or 0
        counts.append(row["photo_count"] or 0)
    counts.sort()
    return filled, flags, distributions, counts


def _render(header, rows, agg, elapsed_s, fetch_item_s, errs, downloads) -> str:
    filled, flags, distributions, counts = _summarize(rows)
    n = len(counts)
    total = agg.get("total_in_query")
    out = [header, "", "## Объём", "",
           f"- Объявлений в выдаче по запросу: **{total if total is not None else '—'}**"]
    pages, cards = agg.get("search_pages", 0), agg.get("cards", 0)
    if "unique_listings" in agg:
        out.append(f"- Страниц выдачи за завершённые запуски — {pages}. "
                   f"Сумма найденных ID по этим запускам — {cards} (включает повторы).")
        unique = agg["unique_listings"]
        out.append(f"- Уникальных ID площадки в базе — **{unique}**. Без подробного разбора — {unique - n}.")
    else:
        out.append(f"- Страниц выдачи загружено: {pages}; карточек из выдачи: {cards}")
    out += [f"- Карточек разобрано: **{n}**.",
            f"- Ошибки карточек по журналу. Загрузка — {agg.get('failed', 0)}, разбор — {agg.get('parse_error', 0)}.",
            f"- Запасной разбор по HTML по итогам запусков — {agg.get('dom_fallback', 0)}.", ""]
    if not n:
        if not agg.get("unique_listings") and not errs:
            out.append("Пока нет объявлений. Для первого полного сбора выберите пункт 1.")
        else:
            out.append("Нет разобранных карточек. Проверьте этап сбора и ошибки в пункте 11.")
        out.extend(f"- Случаев — {e['c']}. {issue(e['kind'])}" for e in errs)
        return "\n".join(out)

    out += ["## Заполненность полей", "", "| Поле | Заполнено |", "|---|---|"]
    out += [f"| {label} | {_pct(filled[f], n)} |" for f, label in KEY_FIELDS]
    out += ["", "## Распределения", "",
            f"- Ремонт: {_top(distributions['renovation'], n)}",
            f"- Продавец: {_top(distributions['seller_type'], n)}",
            f"- Тип дома: {_top(distributions['house_type'], n)}",
            f"- Санузел: {_top(distributions['bathroom'], n)}",
            (f"- Апартаменты: {flags['is_apartments']}, доли: {flags['is_share']}, "
             f"от застройщика: {flags['is_development']}, без фото: {counts.count(0)}"),
            ""]

    mean_ph = statistics.mean(counts)
    avg_kb = None
    out += ["## Фото", "",
            (f"- На объявление: в среднем {mean_ph:.1f}, медиана {statistics.median(counts):.0f}, "
             f"от {counts[0]} до {counts[-1]}; с ≥5 фото — {_pct(sum(c >= 5 for c in counts), n)}"),
            f"- Планировок отдельным полем: {flags['layouts']}"]
    if downloads is None:
        out.append("- Скачивание в этом запуске отключено.")
    else:
        saved = downloads.get("ok", 0)
        if "photo_saved" in downloads:
            out.append(f"- По текущим ссылкам в БД скачано фото — {downloads['photo_saved']}, "
                       f"планировок — {downloads['layout_saved']}.")
        line = f"- Файлы с учётом планировок. Скачано {saved}, ошибок {downloads.get('failed', 0)}."
        if saved and downloads.get("bytes"):
            avg_kb = downloads["bytes"] / saved / 1024
            line += f" Средний размер сохранённого файла **{avg_kb:.0f} КБ**."
        out.append(line)
    out.append("")

    pages = agg.get("timed_pages", agg.get("search_pages", 0) + agg.get("selected", 0))
    out += ["## Скорость и прогноз", ""]
    if fetch_item_s:
        out.append(f"- Загрузка карточки: {fetch_item_s:.1f} с (без пауз)")
    if not pages or not elapsed_s:
        out.append("Недостаточно замеров для прогноза. Нужен успешный запуск с числом страниц и временем их обработки.")
    if pages and elapsed_s:
        wall = elapsed_s / pages
        out.append(f"- По запускам с полными замерами, включая паузы — около {wall:.0f} с на страницу")
        if total:
            out.append(f"- Первичный обход всех {total} карточек: ~{total * wall / 3600:.0f} ч "
                       f"(≈{total * wall / 3600 / 7:.0f} ночей по 7 ч)")
            search_pages = total / 60 * 1.1
            out.append(f"- Ежедневный снимок выдачи (~{search_pages:.0f} страниц): ~{search_pages * wall / 3600:.1f} ч")
            if avg_kb:
                out.append(f"- Фото для {total} объявлений: ~{total * mean_ph * avg_kb / 2**20:.1f} ГБ")
    out.append("")
    if errs:
        out += ["## Ошибки", "", *[f"- Случаев — {e['c']}. {issue(e['kind'])}" for e in errs], ""]
    return "\n".join(out)


def _sum_stats(stats: dict, agg: Counter):
    s = stats.get("search") or {}
    for k in ("search_pages", "cards", "foreign_skipped"):
        agg[k] += s.get(k, 0) or 0
    if s.get("total_in_query") is not None:
        agg["total_in_query"] = s["total_in_query"]
    for key, st in stats.items():
        if key.startswith("items") and isinstance(st, dict):
            for k in ("selected", "parsed", "failed", "parse_error", "dom_fallback"):
                agg[k] += st.get(k, 0) or 0


def pilot_report(con, run_id: int, platform: str, stats: dict, timings: dict, run_started, *, run_finished=None) -> str:
    rows = con.execute(
        """SELECT l.* FROM listings l JOIN observations o
             ON o.platform=l.platform AND o.listing_id=l.listing_id
           WHERE o.run_id=? AND o.source='item' AND l.platform=?""",
        (run_id, platform),
    )
    agg = Counter()
    _sum_stats(stats, agg)
    errs = con.execute("SELECT kind, COUNT(*) c FROM errors WHERE run_id=? GROUP BY kind ORDER BY c DESC",
                       (run_id,)).fetchall()
    fetch_item = statistics.mean(timings["item"]) if timings.get("item") else None
    finished = run_finished or now_msk()
    elapsed = stats.get("fetch_elapsed_s") or (finished - run_started).total_seconds()
    header = (f"# Пилот: отчёт о сборе ({platform})\n\n"
              f"Запуск №{run_id}, {run_started:%d.%m.%Y %H:%M} – {finished:%H:%M} (МСК)")
    return _render(header, rows, agg, elapsed, fetch_item, errs, stats.get("photos"))


def full_report(con, platform: str) -> str:
    # Only presence matters for descriptions. Avoid loading the full text into Python.
    columns = [key for key, _ in KEY_FIELDS if key not in ("rooms_any", "has_photos", "description")]
    columns.extend(["rooms", "is_studio", "is_free_layout", "photo_count", "layout_count",
                    "is_apartments", "is_share", "is_development",
                    "CASE WHEN description <> '' THEN 1 END AS description"])
    rows = con.execute(f"SELECT {', '.join(columns)} FROM listings "
                       "WHERE platform=? AND last_parsed_at IS NOT NULL", (platform,))
    agg = Counter()
    agg["unique_listings"] = con.execute("SELECT COUNT(*) FROM listings WHERE platform=?", (platform,)).fetchone()[0]
    elapsed = 0.0
    runs = con.execute("SELECT * FROM runs WHERE platform=? AND finished_at IS NOT NULL ORDER BY run_id",
                       (platform,)).fetchall()
    agg["timed_pages"] = 0
    for r in runs:
        stats = json.loads(r["stats_json"] or "{}")
        _sum_stats(stats, agg)
        # Use completed runs for both counts and timing. A queued listing may never have been opened.
        if r["mode"] in FETCH_MODES and r["status"] == "ok":
            sample = Counter()
            _sum_stats(stats, sample)
            pages = sample["search_pages"] + sample["selected"]
            seconds = stats.get("fetch_elapsed_s")
            if seconds is None and r["mode"] not in ("pilot", "daily"):
                seconds = (datetime.fromisoformat(r["finished_at"]) -
                           datetime.fromisoformat(r["started_at"])).total_seconds()
            if pages and seconds and seconds > 0:
                elapsed += seconds
                agg["timed_pages"] += pages
    # A crash may leave stats_json empty. Count recorded errors across old and new names.
    counts = dict(con.execute("""SELECT lower(replace(kind,'_','')), COUNT(*)
                                 FROM errors WHERE platform=? AND stage='item' GROUP BY 1""", (platform,)))
    agg["parse_error"] = counts.get("parseerror", 0) + counts.get("idmismatch", 0)
    agg["failed"] = counts.get("fetcherror", 0) + counts.get("unexpectedpage", 0)
    errs = con.execute("SELECT kind, COUNT(*) c FROM errors WHERE platform=? GROUP BY kind ORDER BY c DESC",
                       (platform,)).fetchall()
    total_runs = con.execute("SELECT COUNT(*) FROM runs WHERE platform=?", (platform,)).fetchone()[0]
    header = (f"# Отчёт о сборе по всей базе ({SITES.get(platform, platform)})\n\nСрез на {now_msk():%d.%m.%Y %H:%M} МСК. "
              f"Всего запусков — {total_runs}, с записанным временем окончания — {len(runs)}.")
    downloads = dict(con.execute(
        """SELECT COUNT(downloaded_at) AS ok,
                  COUNT(CASE WHEN COALESCE(kind,'photo')='photo' THEN downloaded_at END) AS photo_saved,
                  COUNT(CASE WHEN kind='layout' THEN downloaded_at END) AS layout_saved,
                  COALESCE(SUM(downloaded_at IS NULL AND attempts > 0), 0) AS failed,
                  COALESCE(SUM(CASE WHEN downloaded_at IS NOT NULL THEN bytes END), 0) AS bytes
           FROM photos WHERE platform=? AND is_current=1""", (platform,)).fetchone())
    return _render(header, rows, agg, elapsed, None, errs, downloads)


def write_full_report(cfg: Config) -> Path:
    with closing(db.read_only(cfg.db_path)) as con:
        text = "\n\n---\n\n".join(full_report(con, platform) for platform in PLATFORMS)
    out = cfg.path("reports", f"report_{now_msk():%Y%m%d_%H%M}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if not os.environ.get("REALTY_NOTEBOOK"):
        print(text)
    print(f"Отчёт сохранён в {out}")
    return out


def print_stats(cfg: Config):
    """Show current queues and the latest failure in each category."""
    print(f"Рабочая база — {cfg.db_path}")
    print(f"Файлы — {cfg.path('photos')}")
    print(f"Отчёты — {cfg.path('reports')}")
    print(f"Журналы — {cfg.path('logs')}")
    if cfg.db_copy_path:
        print(f"Копия базы — {cfg.db_copy_path}")
    with closing(db.read_only(cfg.db_path)) as con:
        pending = progress.pending_stages(con)
        if pending:
            print("\nЕсть незавершённый полный сбор. Если сбор остановился, для продолжения выберите 2.")
        else:
            print("\nНезавершённых полных обходов нет. Для нового сбора выберите 1.")
        for platform in PLATFORMS:
            total, parsed = con.execute(
                "SELECT COUNT(*), COUNT(last_parsed_at) FROM listings WHERE platform=?", (platform,)).fetchone()
            stage = progress.STAGES.get(pending.get(platform), "не требуется")
            print(f"\n{SITES[platform]} — объявлений в базе {total}, подробно разобрано {parsed}. "
                  f"Продолжение — {stage}.")
            for kind, label in (("photo", "Фото"), ("layout", "Планировки")):
                # Download counts reflect database markers rather than a fresh disk scan.
                n, saved, queued = con.execute("""
                    SELECT COUNT(*), COUNT(downloaded_at),
                           COUNT(CASE WHEN downloaded_at IS NULL AND attempts < ? THEN 1 END)
                    FROM photos WHERE platform=? AND is_current=1 AND COALESCE(kind,'photo')=?
                """, (cfg.photos.max_attempts, platform, kind)).fetchone()
                print(f"  {label} по БД — ссылок {n}, скачано {saved}, в очереди {queued}, "
                      f"исчерпаны попытки {n - saved - queued}")
        print("\nПоследние запуски по журналу")
        rows = con.execute("SELECT run_id, platform, mode, started_at, finished_at, status, stats_json FROM runs "
                           "ORDER BY run_id DESC LIMIT 9").fetchall()
        if not rows:
            print("  Запусков пока нет.")
        for row in rows:
            site = SITES.get(row["platform"], row["platform"])
            mode = MODES.get(row["mode"], row["mode"])
            status = STATUSES.get(row["status"], row["status"])
            started = (row["started_at"] or "—")[:16].replace("T", " ")
            finished = (row["finished_at"] or "…")[:16].replace("T", " ")
            print(f"  №{row['run_id']}  {site} · {mode} · {started} → {finished} · {status}")
            if row["status"] == "partial":
                try:
                    info = json.loads(row["stats_json"] or "{}")
                except ValueError:
                    info = {}
                reason = outcome(info) if isinstance(info, dict) else ""
                if reason:
                    print(f"    {reason}")
        if any(row["status"] == "running" for row in rows):
            print("  Если окно сбора закрыто, у прерванного запуска может отсутствовать время завершения.")
        # Normalize time zones before filtering the last 48 hours.
        # Show the latest cause per group without exposing raw URLs or HTML.
        errs = con.execute("""SELECT e.platform, e.stage, e.kind, e.message, e.run_id, g.n
                              FROM errors AS e JOIN (
                                  SELECT MAX(id) AS last_id, COUNT(*) AS n FROM errors
                                  WHERE datetime(ts) >= datetime('now','-2 days')
                                  GROUP BY platform, stage, lower(replace(kind,'_',''))
                              ) AS g ON e.id=g.last_id ORDER BY e.id DESC""").fetchall()
        print("\nОшибки за 48 часов · число случаев и последняя причина в каждой группе")
        for platform, stage, kind, message, run_id, n in errs:
            step = STAGES.get(stage, stage or "этап не указан")
            source = f" · последнее событие в запуске №{run_id}" if run_id is not None else ""
            print(f"  {SITES.get(platform, platform)} · {step} · случаев {n}{source}")
            print(f"    {issue(kind, message)}")
        if not errs:
            print("  Нет записей.")
