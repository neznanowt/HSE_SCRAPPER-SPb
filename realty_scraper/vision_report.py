"""Read the collector's SQLite gallery and publish the vision results."""

from __future__ import annotations

import os
import tempfile
from contextlib import closing
from pathlib import Path

from . import db
from .diagnostics import SITES
from .utils import now_msk
from .vision_model import ROOMS

# Match the downloader's definition of a saved photo. Layouts have a separate kind.
GALLERY = """
FROM photos p JOIN listings l USING (platform, listing_id)
WHERE p.is_current=1 AND COALESCE(p.kind,'photo')='photo'
  AND p.platform IN ('avito','cian','domclick')
  AND p.downloaded_at IS NOT NULL AND COALESCE(p.local_path,'')<>''
"""
LABELS = dict(zip(ROOMS, ("Кухня", "Санузел", "Жилая комната", "Спальня")))


def stats(cfg):
    """Report the last successful scores without loading checkpoints or scanning disks."""
    if not cfg.db_path.is_file():
        print("База ещё не создана. Проверьте путь или запустите сбор через run_scrapper.bat.")
        return
    lines = [f"# Оценки помещений · {now_msk():%d.%m.%Y %H:%M} МСК", ""]
    with closing(db.read_only(cfg.db_path)) as con:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vision_scores'").fetchone()
        counts = dict(con.execute(f"SELECT p.platform, COUNT(DISTINCT p.listing_id) {GALLERY} GROUP BY p.platform"))
        saved = {}
        if exists:
            saved = {site: (n, used) for site, n, used in con.execute("""
                SELECT platform, COUNT(*), SUM(cond_kitchen IS NOT NULL OR cond_bathroom IS NOT NULL
                                             OR cond_living_room IS NOT NULL OR cond_bedroom IS NOT NULL)
                FROM vision_scores GROUP BY platform""")}
        for site in ("avito", "cian", "domclick"):
            n, used = saved.get(site, (0, 0))
            lines.append(f"- {SITES[site]} — с фото по базе {counts.get(site, 0)}, "
                         f"обработано {n}, с оценкой {used}")
        if not exists:
            lines.append("\nОценок ещё нет. Выберите 1 в run_vision.bat после скачивания фотографий.")
        else:
            n, photos, versions = con.execute(
                "SELECT COUNT(*), SUM(photo_count), COUNT(DISTINCT model_hash) FROM vision_scores"
            ).fetchone()
            used = sum(row[1] for row in saved.values())
            lines.extend(["", f"Обработано квартир — {n}, снимков — {photos or 0}.",
                          f"Есть хотя бы одна оценка — {used}. Без оценки — {n - used}.",
                          "После смены фотографий или модели актуализируйте результаты пунктом 1.", ""])
            if versions > 1:
                lines.append("В базе есть результаты разных версий модели или настроек.")
            for room, label in LABELS.items():
                col = "cond_" + room
                levels = dict(con.execute(f"SELECT {col}, COUNT(*) FROM vision_scores "
                                          f"WHERE {col} IS NOT NULL GROUP BY {col}"))
                if levels:
                    distribution = " / ".join(str(levels.get(i, 0)) for i in range(1, 6))
                    lines.append(f"- {label} · всего {sum(levels.values())} · по баллам от 1 до 5 — {distribution}")
    report = cfg.path("reports", "vision", "summary.md")
    print("\n".join(lines))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nСводка — {report}")


def workbook(con, cfg, rooms, version):
    """Stream the original four sheets. Only include galleries verified in this run."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell

    book = Workbook(write_only=True)

    def sheet(name, header):
        ws = book.create_sheet(name)
        ws.freeze_panes = "B2"
        ws.append(header)
        return ws

    columns = [f"{field}_{room}" for room in rooms for field in ("has", "n", "n_used", "cond_raw", "cond")]
    wide = sheet("by_home", ["property_id", *columns, "rooms_missing"])
    long = sheet("by_home_room", ["property_id", "pred_room", "n_photos", "n_used", "condition_raw",
                                  "condition", "mean_room_conf", "min_photo_value", "max_photo_value"])
    photos = sheet("photos", ["property_id", "position", "photo_name", "image_path", "pred_room", "room_conf",
                              "prob_1", "prob_2", "prob_3", "prob_4", "prob_5"])
    for row in con.execute("""SELECT s.* FROM vision_scores s JOIN vision_export USING(platform, listing_id)
                              ORDER BY platform, listing_id"""):
        key = f"{row['platform']}__{row['listing_id']}"
        wide.append([key, *(row[c] for c in columns), row["rooms_missing"]])
        groups = {r: [] for r in rooms}
        for p in con.execute("""SELECT * FROM vision_photos WHERE platform=? AND listing_id=? ORDER BY local_path""",
                             (row["platform"], row["listing_id"])):
            if p["room_conf"] < cfg.vision.room_conf_min:
                continue
            room = p["pred_room"]
            if room in groups:
                groups[room].append(p)
            # Treat paths and labels as text even if a source string starts with '='.
            path = Path(p["local_path"])
            cells = [WriteOnlyCell(photos, s) for s in (path.name, path.as_posix(), room)]
            for cell in cells:
                cell.data_type = "s"
            photos.append([key, p["position"], *cells, p["room_conf"], *(p[f"prob_{i}"] for i in range(1, 6))])
        for room, group in groups.items():
            if group:
                used = [p["photo_value"] for p in group if p["photo_value"] is not None]
                long.append([key, room, len(group), len(used), row[f"cond_raw_{room}"], row[f"cond_{room}"],
                             round(sum(p["room_conf"] for p in group) / len(group), 3),
                             round(min(used), 2) if used else None, round(max(used), 2) if used else None])
    info = sheet("readme", ["Параметр", "Значение"])
    for item in [("property_id", "Площадка и ID через __"), ("image_path", "Путь относительно папки данных"),
                 ("condition", "1–5. Пусто, если оценки нет"), ("model_hash", version),
                 ("PROB_CUTOFF", cfg.vision.prob_cutoff), ("ROOM_CONF_MIN", cfg.vision.room_conf_min),
                 ("Сформировано", now_msk().isoformat())]:
        info.append(item)

    dest = cfg.path("reports", "vision", "condition_by_home.xlsx")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".xlsx") as f:
        temp = Path(f.name)
    try:
        book.save(temp)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
