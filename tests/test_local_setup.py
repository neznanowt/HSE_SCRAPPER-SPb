import sqlite3
import zipfile

import pytest
import yaml

from realty_scraper import db, local_setup
from realty_scraper.config import load_config


def test_setup_wizard_finds_drive_and_writes_config(tmp_path, monkeypatch):
    drive = tmp_path / "G" / "Мой диск"
    drive.mkdir(parents=True)
    monkeypatch.setattr(local_setup, "find_drive_roots", lambda: [drive])
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    # Seed a new local database from an existing shared snapshot.
    shared = drive / "Scraper_avito" / "data" / "realty.sqlite"
    con = db.connect(shared)
    con.execute("INSERT INTO listings(platform, listing_id) VALUES ('avito', '1')")
    con.commit()
    con.close()
    (drive / "Scraper_avito" / "seller_salt.txt").write_text("team-salt")

    cfg_path = local_setup.run_setup(tmp_path / "config.yaml", answers=[""])
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["browser"]["mode"] == "connect"
    assert raw["seller_hash_salt"] == "team-salt"
    cfg = load_config(cfg_path)
    assert cfg.data_path == drive / "Scraper_avito" / "data"
    assert cfg.db_path == tmp_path / "appdata" / "AvitoScraper" / "realty.sqlite"
    assert cfg.db_copy_path == shared
    assert sqlite3.connect(cfg.db_path).execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 1

    # Declining a second setup must leave hand-edited settings intact.
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "# моя правка\n", encoding="utf-8")
    local_setup.run_setup(cfg_path, answers=["n"])
    assert "# моя правка" in cfg_path.read_text(encoding="utf-8")


def _archive(tmp_path, overrides=None, omit=()):
    files = {path: b"" for path in local_setup.REQUIRED_FILES}
    files.update({
        "realty_scraper/__init__.py": b"version = 2\n",
        "MAIN/run_scrapper.bat": b"@echo off\n",
        "README.md": b"New manual",
        "СТАРТ.txt": b"Start here",
        "config.yaml": b"unexpected",
        "data/realty.sqlite": b"unexpected",
        "data/photos/example.jpg": b"unexpected",
        "vision_eval/checkpoints/room.pt": b"unexpected",
        "vision_eval/new_photo/101/00_test.jpg": b"unexpected",
        "econometrics/room_conditions_new.xlsx": b"unexpected",
        ".venv-vision/example": b"unexpected",
        "windows/run.bat": b"unexpected",
        "econometrics/econometrics_predictions_real_estate.py": b"price = 1",
        "econometrics/hedonic_regression.png": b"formula",
        ".venv/example": b"unexpected",
        "realty_scraper/config.yaml": b"unexpected",
        "tests/skip.py": b"unexpected",
        "realty_scraper/notebook.py": b"unexpected",
        "MAIN/old.bat": b"unexpected",
    })
    files.update(overrides or {})
    path = tmp_path / "main.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            if name not in omit:
                archive.writestr("HSE_SCRAPPER-SPb-main/" + name, content)
    return path.as_uri()


def _installation(tmp_path):
    root = tmp_path / "project"
    for name in ("realty_scraper", ".venv", "data"):
        (root / name).mkdir(parents=True)
    (root / "realty_scraper/__init__.py").write_bytes(b"version = 1\n")
    (root / "README.md").write_bytes(b"Old manual")
    (root / "config.yaml").write_bytes(b"local settings")
    (root / ".venv/example").write_bytes(b"environment")
    (root / "data/realty.sqlite").write_bytes(b"local database")
    return root


def test_update_from_github_zip_keeps_settings_and_data(tmp_path):
    root = _installation(tmp_path)
    url = _archive(tmp_path)
    assert "обновлён" in local_setup.run_update(root, url)
    assert (root / "realty_scraper/__init__.py").read_bytes() == b"version = 2\n"
    assert (root / "MAIN/run_scrapper.bat").read_bytes() == b"@echo off\r\n"
    assert (root / "СТАРТ.txt").read_bytes() == b"Start here"
    assert (root / "README.md").read_bytes() == b"New manual"
    assert (root / "config.yaml").read_bytes() == b"local settings"
    assert (root / ".venv/example").read_bytes() == b"environment"
    assert (root / "data/realty.sqlite").read_bytes() == b"local database"
    assert (root / "econometrics/econometrics_predictions_real_estate.py").read_bytes() == b"price = 1"
    assert (root / "econometrics/hedonic_regression.png").read_bytes() == b"formula"
    for file in ("data/photos", "realty_scraper/config.yaml", "realty_scraper/notebook.py", "tests", "MAIN/old.bat",
                 "vision_eval/checkpoints", "vision_eval/new_photo", "econometrics/room_conditions_new.xlsx",
                 ".venv-vision", "windows/run.bat"):
        assert not (root / file).exists()
    assert "совпадают" in local_setup.run_update(root, url)
    backup, = (root / ".code-backups").glob("*.zip")
    with zipfile.ZipFile(backup) as old:
        assert set(old.namelist()) == {"README.md", "realty_scraper/__init__.py"}
        assert old.read("README.md") == b"Old manual"


@pytest.mark.parametrize("overrides, omit", [
    ({"realty_scraper/../config.yaml": b"wrong"}, ()),
    ({"realty_scraper/cli.py": b"syntax error !"}, ()),
    ({}, ("MAIN/run_scrapper.bat",)),
    ({}, ("MAIN/run_vision.bat",)),
    ({}, ("vision_eval/predict.py",)),
])
def test_bad_archive_never_changes_installation(tmp_path, overrides, omit):
    root = _installation(tmp_path)
    with pytest.raises(RuntimeError):
        local_setup.run_update(root, _archive(tmp_path, overrides, omit))
    assert (root / "realty_scraper/__init__.py").read_bytes() == b"version = 1\n"
    assert (root / "config.yaml").read_bytes() == b"local settings"
    assert not (root / ".code-backups").exists()


def test_write_failure_restores_old_files_and_removes_new_ones(tmp_path, monkeypatch):
    root = _installation(tmp_path)
    replace = local_setup.os.replace

    def fail_on_menu(src, dst):
        if dst == root / "MAIN/run_scrapper.bat":
            raise PermissionError("locked")
        replace(src, dst)

    monkeypatch.setattr(local_setup.os, "replace", fail_on_menu)
    with pytest.raises(RuntimeError, match="отменено"):
        local_setup.run_update(root, _archive(tmp_path))
    assert (root / "realty_scraper/__init__.py").read_bytes() == b"version = 1\n"
    assert (root / "README.md").read_bytes() == b"Old manual"
    assert not (root / "СТАРТ.txt").exists()
    assert not (root / "MAIN/run_setup.bat").exists()
    assert not list(root.rglob(".code-update-*"))


def test_replacements_inherit_the_destination_directory(tmp_path, monkeypatch):
    root = _installation(tmp_path)
    replace = local_setup.os.replace
    targets = []

    def check_sibling(src, dst):
        assert src.parent == dst.parent
        targets.append(dst)
        replace(src, dst)

    monkeypatch.setattr(local_setup.os, "replace", check_sibling)
    local_setup.run_update(root, _archive(tmp_path))
    assert targets[-1] == root / "MAIN/run_scrapper.bat"
    assert not list(root.rglob(".code-update-*"))
