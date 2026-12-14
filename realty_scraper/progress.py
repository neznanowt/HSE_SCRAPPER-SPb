"""Track the first unfinished stage for each platform. Queues are rebuilt from committed rows."""

import sqlite3

from . import db
from .platforms.avito import PLATFORM as AVITO

STAGES = {"search": "выдача", "items": "карточки", "photos": "фото и планировки"}


def clear_scan(con, platform):
    con.execute("DELETE FROM catalog_pages WHERE platform=?", (platform,))
    con.execute("DELETE FROM catalog_scans WHERE platform=?", (platform,))


def pending_stages(con: sqlite3.Connection) -> dict[str, str]:
    """Recover progress from older databases that only stored page checkpoints."""
    stages = {}
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='collection_progress'").fetchone():
        stages.update(con.execute("SELECT platform, stage FROM collection_progress"))
    if con.execute("SELECT 1 FROM avito_search_checkpoint WHERE id=1").fetchone():
        stages.setdefault(AVITO, "search")
    for platform, url in con.execute("SELECT platform, next_url FROM catalog_scans"):
        # A null next URL means all search pages are committed.
        stages.setdefault(platform, "search" if url else "items")
    return stages


def prepare(con: sqlite3.Connection, platforms: list[str], start: str) -> dict[str, str]:
    """Choose starting stages under the run lock before opening browser tabs."""
    pending = pending_stages(con)
    plan = {}
    with con:
        for platform in platforms:
            if start == "resume" and platform not in pending:
                continue
            if start == "fresh":
                # A fresh search resets cursors but preserves listings, observations and downloads.
                if platform == AVITO:
                    db.clear_avito_search(con)
                else:
                    clear_scan(con, platform)
            stage = "search" if start == "fresh" else pending.get(platform, "search")
            con.execute("INSERT OR REPLACE INTO collection_progress(platform, stage) VALUES (?,?)",
                        (platform, stage))
            plan[platform] = stage
    return plan


def advance(con: sqlite3.Connection, platform: str, stage: str | None):
    """Advance after committing data. Remove the checkpoint when the platform is finished."""
    with con:
        if platform == AVITO and stage == "items":
            db.clear_avito_search(con)
        if stage is None:
            if platform != AVITO:
                clear_scan(con, platform)
            con.execute("DELETE FROM collection_progress WHERE platform=?", (platform,))
        else:
            con.execute("UPDATE collection_progress SET stage=? WHERE platform=?", (stage, platform))
