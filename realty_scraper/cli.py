"""Command-line entry point for collection, reporting and maintenance."""

from __future__ import annotations

import argparse
import sys
from contextlib import closing
from pathlib import Path

from . import db
from .config import load_config
from .diagnostics import SITES, STATUSES, explain
from .models import BlockedError, BrowserClosed, BrowserUnavailable
from .platforms import PLATFORMS

EXIT_OK, EXIT_ERROR, EXIT_PARTIAL, EXIT_BLOCKED = 0, 1, 2, 3


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="realty_scraper", description="Сбор объявлений о квартирах в Санкт-Петербурге")
    p.add_argument("--config", "-c", help="путь к config.yaml (по умолчанию ./config.yaml или $REALTY_CONFIG)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="создать папку данных и базу")
    sub.add_parser("probe", help="проверка на живом сайте: 1 страница выдачи, фильтр по цене, 1 карточка")

    sp = sub.add_parser("pilot", help="пилот: N свежих объявлений → карточки → фото → отчёт")
    sp.add_argument("-n", type=int, help="размер пилота (Авито 500, Циан 10, Домклик 3)")
    sp.add_argument("--platform", choices=PLATFORMS, default="avito")
    sp.add_argument("--no-photos", action="store_true")

    sp = sub.add_parser("collect", help="совместный пилот Авито, Циана и Домклик")
    sp.add_argument("--platform", choices=PLATFORMS, action="append",
                    help="площадка, можно повторить. По умолчанию все три")
    sp.add_argument("-n", type=int, default=3, help="число карточек на площадку, по умолчанию 3")
    sp.add_argument("--no-photos", action="store_true")

    sp = sub.add_parser("daily", help="ежедневный запуск: вся выдача, новые карточки, проверка снятых, фото")
    sp.add_argument("--budget-hours", type=float, default=7.0, help="лимит времени запуска (0 — без лимита)")
    sp.add_argument("--resume-search", action="store_true", help="дособрать остановленный полный обход Авито")
    sp.add_argument("--no-photos", action="store_true")

    sp = sub.add_parser("daily-all", help="выдача, карточки и фото выбранных площадок")
    sp.add_argument("--platform", choices=PLATFORMS, action="append",
                    help="площадку можно указать несколько раз, по умолчанию все три")
    sp.add_argument("--budget-hours", type=float, default=7.0, help="общий лимит в часах, 0 — без ограничения")
    sp.add_argument("--no-photos", action="store_true")
    start = sp.add_mutually_exclusive_group()
    start.add_argument("--fresh", action="store_true", help="начать с первой страницы, сохранив объявления и фото")
    start.add_argument("--resume", action="store_true", help="продолжить только незавершённые площадки и этапы")

    for command, description in (
        ("search-all", "только выдача всех площадок с первой страницы"),
        ("items-all", "разбор новых карточек по собранным ID на всех площадках"),
        ("photos-all", "скачивание фото и планировок на всех площадках"),
    ):
        sp = sub.add_parser(command, help=description)
        sp.add_argument("--platform", choices=PLATFORMS, action="append")

    sp = sub.add_parser("search", help="только выдача")
    sp.add_argument("--max-cards", type=int)
    sp.add_argument("--no-slice", action="store_true", help="без нарезки по цене (не больше 100 страниц)")
    sp.add_argument("--resume", action="store_true", help="дособрать остановленный полный обход Авито")

    sp = sub.add_parser("items", help="только карточки")
    sp.add_argument("--platform", choices=PLATFORMS, default="avito")
    sp.add_argument("--mode", choices=["new", "refresh", "verify"], default="new")
    sp.add_argument("--limit", type=int)

    sp = sub.add_parser("photos", help="только скачивание фото")
    sp.add_argument("--platform", choices=PLATFORMS, default="avito")
    sp.add_argument("--listing-id", action="append", help="ограничить загрузку этим ID (можно повторить)")
    sp.add_argument("--limit", type=int)

    sub.add_parser("reparse", help="повторно разобрать сохранённые страницы карточек")
    sub.add_parser("stats", help="сводка по базе, запускам и ошибкам")
    sub.add_parser("report", help="отчёт по всей базе: заполненность полей, фото, скорость, прогноз объёма")
    sp = sub.add_parser("backup", help="резервная копия базы в data/backup")
    sp.add_argument("--keep", type=int, default=14)
    sp = sub.add_parser("export", help="выгрузить listings.csv и photos.csv")
    sp.add_argument("--out", default=None, help="папка (по умолчанию data/export)")
    sp = sub.add_parser("setup", help="настройка на этом компьютере")
    sp.add_argument("--local", action="store_true", help="локальная установка без вопросов и Google Drive")
    sub.add_parser("chrome", help="открыть отдельное окно Chrome сборщика (например, чтобы войти на Авито)")
    sub.add_parser("update", help="обновить код с GitHub")

    args = p.parse_args(argv)
    if args.cmd == "setup":
        from .local_setup import run_setup, setup_local
        setup = setup_local if args.local else run_setup
        try:
            setup(Path(args.config) if args.config else None)
        except Exception as exc:
            detail = str(exc) if isinstance(exc, ValueError) else explain(exc)
            print(f"Не удалось завершить настройку. {detail}", file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK
    if args.cmd == "update":
        from .local_setup import run_update
        try:
            print(run_update())
        except Exception as e:  # noqa: BLE001
            print(f"Не удалось обновить код. Проверьте доступ к GitHub и права на папку. {explain(e)}",
                  file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK
    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else explain(exc)
        print(f"Проверьте настройки — {detail}", file=sys.stderr)
        return EXIT_ERROR
    if args.cmd == "chrome":
        from .local_setup import open_chrome
        try:
            open_chrome(cfg.browser)
        except BrowserUnavailable as e:
            print(e, file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK

    try:
        if args.cmd == "init":
            cfg.data_path.mkdir(parents=True, exist_ok=True)
            db.connect(cfg.db_path).close()
            print(f"База создана: {cfg.db_path}")
            return EXIT_OK
        if args.cmd == "stats":
            from .report import print_stats
            print_stats(cfg)
            return EXIT_OK
        if args.cmd == "report":
            from .report import write_full_report
            write_full_report(cfg)
            return EXIT_OK
        # Keep reporting usable without importing the browser or image processing libraries.
        from . import pipeline
        if args.cmd == "backup":
            pipeline.backup_db(cfg, keep=args.keep)
            return EXIT_OK
        if args.cmd == "export":
            pipeline.export_csv(cfg, Path(args.out) if args.out else cfg.path("export"))
            return EXIT_OK
        if args.cmd == "probe":
            pipeline.run_probe(cfg)
        elif args.cmd == "pilot":
            if args.n is not None and args.n < 1:
                p.error("-n должно быть положительным")
            pipeline.run_platform_pilot(cfg, args.platform, args.n or pipeline.PILOT_SIZES[args.platform],
                                        photos=not args.no_photos)
        elif args.cmd in ("collect", "daily-all", "search-all", "items-all", "photos-all"):
            platforms = list(dict.fromkeys(args.platform or PLATFORMS))
            if args.cmd == "daily-all":
                if args.budget_hours < 0:
                    p.error("--budget-hours должно быть неотрицательным")
                start = "fresh" if args.fresh else "resume" if args.resume else "auto"
                statuses = pipeline.run_daily_all(cfg, platforms, args.budget_hours or None, not args.no_photos,
                                                  start=start)
                if not statuses:
                    print("Незавершённых полных обходов нет. Для нового сбора выберите пункт 1.")
                    return EXIT_OK
            elif args.cmd == "search-all":
                statuses = pipeline.run_search_all(cfg, platforms)
            elif args.cmd == "items-all":
                statuses = pipeline.run_items_all(cfg, platforms)
            elif args.cmd == "photos-all":
                statuses = pipeline.run_photos_all(cfg, platforms)
            else:
                if args.n < 1:
                    p.error("-n должно быть положительным")
                statuses = pipeline.run_collection(cfg, platforms, n=args.n, photos=not args.no_photos)
            print("\nРезультат сбора")
            for platform, status in statuses.items():
                print(f"  {SITES.get(platform, platform)} — {STATUSES.get(status, status)}")
            results = set(statuses.values())
            if results == {"ok"}:
                return EXIT_OK
            print(f"Подробности — пункт 13 и журналы в {cfg.path('logs')}")
            if "blocked" in results and len(results) > 1:
                print("Для площадок с ограничением дождитесь восстановления доступа.")
            if results == {"blocked"}:
                return EXIT_BLOCKED
            return EXIT_PARTIAL if results & {"ok", "partial"} else EXIT_ERROR
        elif args.cmd == "daily":
            pipeline.run_daily(cfg, budget_hours=args.budget_hours or None, photos=not args.no_photos,
                               resume_search=args.resume_search)
        elif args.cmd == "search":
            if args.resume and (args.no_slice or args.max_cards is not None):
                p.error("--resume нельзя сочетать с --no-slice или --max-cards")
            pipeline.run_search(cfg, args.max_cards, sliced=not args.no_slice, resume=args.resume)
        elif args.cmd == "items":
            pipeline.run_items(cfg, args.mode, args.limit, platform=args.platform)
        elif args.cmd == "photos":
            pipeline.run_photos(cfg, args.limit, args.listing_id, platform=args.platform)
        elif args.cmd == "reparse":
            pipeline.run_reparse(cfg)
        status = _last_status(cfg)
    except BlockedError:
        return EXIT_BLOCKED
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("Сбор прерван. После остановки полного сбора выберите пункт 2.", file=sys.stderr)
        return EXIT_ERROR
    except BrowserUnavailable as exc:
        # A shared Chrome launch can fail before any worker has a run record.
        print(explain(exc), file=sys.stderr)
        return EXIT_ERROR
    except BrowserClosed:
        return EXIT_ERROR
    except Exception as e:  # noqa: BLE001
        print(explain(e), file=sys.stderr)
        return EXIT_ERROR
    return {"ok": EXIT_OK, "partial": EXIT_PARTIAL, "blocked": EXIT_BLOCKED}.get(status, EXIT_ERROR)


def _last_status(cfg) -> str | None:
    # Reading an exit status must never create a database.
    with closing(db.read_only(cfg.db_path)) as con:
        row = con.execute("SELECT status FROM runs ORDER BY run_id DESC LIMIT 1").fetchone()
    return row["status"] if row else None


if __name__ == "__main__":
    sys.exit(main())
