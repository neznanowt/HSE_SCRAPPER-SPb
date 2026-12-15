"""Score downloaded listings without a browser or a second copy of the photos."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sqlite3
import sys
from contextlib import closing
from importlib.util import find_spec
from itertools import groupby
from pathlib import Path

from . import db, vision_report
from .config import load_config
from .diagnostics import explain
from .utils import RunLock, iso, now_msk
from .vision_model import ROOMS, PhotoError, Predictor, aggregate, checkpoints, fingerprint

log = logging.getLogger("realty.vision")

ROOM_FIELDS = ",\n".join(
    f"has_{r} INTEGER, n_{r} INTEGER, n_used_{r} INTEGER, cond_raw_{r} REAL, cond_{r} INTEGER"
    for r in ROOMS
)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS vision_scores (
    platform TEXT NOT NULL, listing_id TEXT NOT NULL, run_id INTEGER NOT NULL,
    scored_at TEXT NOT NULL, model_hash TEXT NOT NULL, gallery_hash TEXT NOT NULL,
    photo_count INTEGER NOT NULL, rooms_missing TEXT NOT NULL,
    {ROOM_FIELDS},
    PRIMARY KEY (platform, listing_id)
);
CREATE TABLE IF NOT EXISTS vision_photos (
    platform TEXT NOT NULL, listing_id TEXT NOT NULL, local_path TEXT NOT NULL, position INTEGER,
    pred_room TEXT NOT NULL, room_conf REAL NOT NULL, prob_1 REAL, prob_2 REAL,
    prob_3 REAL, prob_4 REAL, prob_5 REAL, photo_value REAL,
    PRIMARY KEY (platform, listing_id, local_path)
);
CREATE TEMP TABLE vision_export (
    platform TEXT, listing_id TEXT, PRIMARY KEY (platform, listing_id)
);
"""


def galleries(con):
    rows = con.execute(f"""SELECT p.platform, p.listing_id, p.local_path, p.position, p.sha1, p.downloaded_at
                           {vision_report.GALLERY} ORDER BY p.platform, p.listing_id, p.local_path, p.url""")
    for key, group in groupby(rows, key=lambda row: (row["platform"], row["listing_id"])):
        yield key, list(group)


def gallery_files(cfg, key, rows):
    """Use only the files the downloader registered for this platform and listing."""
    folder = cfg.path("photos").resolve()
    expected = folder.joinpath(*key)
    paths, signature = {}, hashlib.sha256()
    for row in rows:
        try:
            path = (cfg.data_path / row["local_path"]).resolve(strict=True)
            if (path.parent != expected or not path.is_relative_to(folder)
                    or path.suffix.lower() not in (".jpg", ".jpeg")):
                raise ValueError("unexpected photo location")
            size = path.stat()
            if not size.st_size:
                raise ValueError("empty file")
        except (OSError, ValueError, RuntimeError) as exc:
            raise PhotoError(f"Проверьте файл {row['local_path']}") from exc
        if path not in paths:
            paths[path] = row
            meta = (*row, size.st_size, size.st_mtime_ns)
            signature.update(repr(meta).encode())
    return paths, signature.hexdigest()


def save(con, key, run, version, signature, paths, predictions, rooms, cfg):
    fields = aggregate(predictions, rooms, cfg.vision.room_conf_min)
    fields.update(platform=key[0], listing_id=key[1], run_id=run, scored_at=iso(now_msk()),
                  model_hash=version, gallery_hash=signature, photo_count=len(paths))
    # Commit a complete home at a time. An interruption leaves its previous result intact.
    with con:
        con.execute("DELETE FROM vision_photos WHERE platform=? AND listing_id=?", key)
        con.executemany("""INSERT INTO vision_photos
            (platform, listing_id, local_path, position, pred_room, room_conf,
             prob_1, prob_2, prob_3, prob_4, prob_5, photo_value)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(*key, row["local_path"], row["position"], p.room, p.confidence, *p.probabilities, p.value)
             for row, p in zip(paths.values(), predictions, strict=True)])
        names = ", ".join(fields)
        placeholders = ", ".join(":" + col for col in fields)
        con.execute(f"INSERT OR REPLACE INTO vision_scores ({names}) VALUES ({placeholders})", fields)


def process(con, cfg, run, mode, files, counts):
    rooms = [r for r in ROOMS if r in files]
    version = fingerprint(files, cfg.vision)
    counts.update(model_hash=version, rooms=rooms, prob_cutoff=cfg.vision.prob_cutoff,
                  room_conf_min=cfg.vision.room_conf_min)
    predictor = None
    for i, (key, rows) in enumerate(galleries(con), 1):
        try:
            paths, signature = gallery_files(cfg, key, rows)
            previous = con.execute("""SELECT 1 FROM vision_scores WHERE platform=? AND listing_id=?
                                      AND model_hash=? AND gallery_hash=?""", (*key, version, signature)).fetchone()
            if mode == "new" and previous:
                counts["skipped"] += 1
            else:
                if predictor is None:
                    print("Загружаю модели…", flush=True)
                    predictor = Predictor(files, cfg.vision)
                    print(f"Устройство — {predictor.device}", flush=True)
                predictions = predictor.predict(list(paths))
                save(con, key, run, version, signature, paths, predictions, rooms, cfg)
                counts["processed"] += 1
                counts["photos"] += len(paths)
            con.execute("INSERT INTO vision_export VALUES (?,?)", key)
        except PhotoError as exc:
            counts["failed"] += 1
            db.log_error(con, run, key[0], "vision", None, "vision_photo", f"{key[1]} — {exc}", now_msk())
            log.warning("%s %s — %s", *key, exc)
            if counts["failed"] <= 3:
                print(f"{key[0]} {key[1]} — {exc}. Квартира пропущена, данные не изменились.")
        if i % 50 == 0:
            print(f"Проверено {i}. Обработано {counts['processed']}, пропущено {counts['skipped']}, "
                  f"ошибок {counts['failed']}.", flush=True)
    con.commit()
    print(f"Обработано квартир — {counts['processed']}, фото — {counts['photos']}. "
          f"Без изменений — {counts['skipped']}. Ошибок — {counts['failed']}.")
    if counts["processed"] + counts["skipped"]:
        try:
            print("Выгружаю результаты в Excel…", flush=True)
            print(f"Книга — {vision_report.workbook(con, cfg, rooms, version)}")
        except (OSError, ValueError) as exc:
            db.log_error(con, run, "all", "vision", None, "vision_export", exc, now_msk())
            counts["export_failed"] = True
            log.exception("Excel export failed")
            print("Оценки сохранены в SQLite. Проверьте права на отчёты, закройте книгу Excel и повторите пункт 1.")
    else:
        print("Нет подходящих фотографий. Проверьте пути и скачивание в пункте 5 run_scrapper.bat. Книга не обновлялась.")


def score(cfg, mode, files):
    with RunLock(cfg.db_path.with_suffix(".lock")):
        # Validate the selected database before creating any score tables.
        with closing(db.read_only(cfg.db_path)) as source:
            source.execute(f"SELECT p.local_path, p.sha1 {vision_report.GALLERY} LIMIT 0")
        with closing(db.connect(cfg.db_path)) as con:
            con.executescript(SCHEMA)
            run = db.start_run(con, f"vision_{mode}", "all", now_msk())
            counts = dict(processed=0, skipped=0, photos=0, failed=0)
            status = "error"
            log.info("Run %s, %s, %s", run, mode, cfg.db_path)
            try:
                process(con, cfg, run, mode, files, counts)
                status = "partial" if counts["failed"] or counts.get("export_failed") else "ok"
            except KeyboardInterrupt:
                status = "interrupted"
                raise
            except Exception as exc:
                db.log_error(con, run, "all", "vision", None, "vision_failed", exc, now_msk())
                raise
            finally:
                db.finish_run(con, run, status, now_msk(), counts, None)
                log.info("Run %s, %s, %s", run, status, counts)
        if cfg.db_copy_path and cfg.db_copy_path.resolve() != cfg.db_path.resolve():
            try:
                db.copy_db(cfg.db_path, cfg.db_copy_path)
            except (OSError, sqlite3.Error):
                log.exception("Database backup failed")
                print(f"Локальная база сохранена. Закройте файл копии и проверьте доступ к {cfg.db_copy_path}.")
                return 2
    return 0 if status == "ok" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description="Оценка состояния помещений по снимкам из базы сборщика")
    parser.add_argument("command", choices=("new", "all", "stats"))
    parser.add_argument("--config", type=Path, help="Путь к config.yaml сборщика")
    parser.add_argument("--checkpoints", type=Path, help="Папка с обученными моделями")
    args = parser.parse_args(argv)
    try:
        try:
            cfg = load_config(args.config)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        folder = args.checkpoints or cfg.path("checkpoints")
        print(f"База — {cfg.db_path}\nФото — {cfg.path('photos')}\nМодели — {folder}", flush=True)
        if args.command == "stats":
            vision_report.stats(cfg)
            return 0
        v = cfg.vision
        if not (all(type(x) in (float, int) and 0 <= x <= 1 for x in (v.prob_cutoff, v.room_conf_min))
                and type(v.batch_size) is int and v.batch_size > 0):
            raise RuntimeError("В разделе vision оба порога должны быть от 0 до 1, batch_size — целое число от 1.")
        folder.mkdir(parents=True, exist_ok=True)
        files = checkpoints(folder)
        if any(find_spec(pkg) is None for pkg in ("torch", "torchvision", "openpyxl")):
            print("Нужны библиотеки для оценки. Выполните MAIN\\run_vision.bat setup.")
            return 4
        logfile = cfg.path("logs", f"{now_msk():%Y-%m-%d}_vision.log")
        logfile.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=logfile, encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
        print(f"Журнал — {logfile}", flush=True)
        return score(cfg, args.command, files)
    except ImportError:
        print(r"Не удалось загрузить библиотеки. В папке программы запустите MAIN\run_vision.bat setup.")
        return 4
    except KeyboardInterrupt:
        print("Остановлено. Завершённые квартиры сохранены. Для продолжения выберите 1 в run_vision.bat.")
        return 130
    except Exception as exc:
        if logging.getLogger().handlers:
            log.exception("Vision command failed")
        print(f"Оценка не выполнена. {explain(exc)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
