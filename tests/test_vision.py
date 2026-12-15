"""Verify scoring and resume semantics without downloading any models."""

from contextlib import closing

import pytest

from realty_scraper import db, vision
from realty_scraper.config import Config
from realty_scraper.vision_model import Prediction, aggregate, photo_value


def test_cutoff_and_rounding():
    assert photo_value([0.2] * 5, 0.25) is None
    assert photo_value([0.25, 0.25, 0.25, 0.25, 0], 0.25) == 2.5
    results = [
        Prediction("kitchen", 0.9, (), 2.5),
        Prediction("kitchen", 0.8, (), None),
        Prediction("bathroom", 0.1, (), 1),
    ]
    score = aggregate(results, ["kitchen", "bathroom"], 0.5)
    assert score["cond_kitchen"] == 3 and score["cond_raw_kitchen"] == 2.5
    assert score["n_kitchen"] == 2 and score["n_used_kitchen"] == 1
    assert score["cond_bathroom"] is None and score["rooms_missing"] == "bathroom"


def test_resume_per_platform_and_retain_previous_results(tmp_path, monkeypatch):
    cfg = Config(base_dir=tmp_path)
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"version 1")
    files = {"room": weights, "kitchen": weights}
    sites = ("avito", "cian", "domclick")
    calls = []

    class Predictor:
        device = "test"

        def __init__(self, *_):
            pass

        def predict(self, paths):
            assert len(paths) == 1
            calls.append(paths[0].parent.parent.name)
            return [Prediction("kitchen", 1.0, (0, 0, 1, 0, 0), 3.0)]

    monkeypatch.setattr(vision, "Predictor", Predictor)
    monkeypatch.setattr(vision.vision_report, "workbook", lambda *_: "test")
    with closing(db.connect(cfg.db_path)) as con, con:
        for site in sites:
            con.execute("INSERT INTO listings(platform, listing_id) VALUES (?, '1')", (site,))
            path = cfg.path("photos", site, "1", "00_test.jpg")
            path.parent.mkdir(parents=True)
            path.write_bytes(b"test")
            for name, kind, current in [("00_test", "photo", 1), ("plan", "layout", 1), ("old", "photo", 0)]:
                rel = path.with_stem(name).relative_to(cfg.data_path)
                con.execute("""INSERT INTO photos(platform, listing_id, url, kind, is_current, local_path, downloaded_at)
                               VALUES (?, '1', ?, ?, ?, ?, '2026-01-01')""", (site, name, kind, current, str(rel)))

    assert vision.score(cfg, "new", files) == 0
    assert sorted(calls) == sorted(sites)
    calls.clear()
    assert vision.score(cfg, "new", files) == 0
    assert not calls

    photo = cfg.path("photos", "cian", "1", "00_test.jpg")
    photo.unlink()
    assert vision.score(cfg, "new", files) == 2
    with closing(db.read_only(cfg.db_path)) as con:
        assert con.execute("SELECT COUNT(*) FROM vision_scores WHERE cond_kitchen=3").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM vision_photos").fetchone()[0] == 3

    photo.write_bytes(b"changed")
    assert vision.score(cfg, "new", files) == 0
    assert calls == ["cian"]
    for mode in ("new", "all"):
        calls.clear()
        weights.write_bytes(b"version 2")
        assert vision.score(cfg, mode, files) == 0
        assert sorted(calls) == sorted(sites)


@pytest.mark.parametrize("filename", ["run_scrapper.bat", "run_setup.bat", "run_vision.bat"])
def test_launchers_in_main(filename):
    from realty_scraper.local_setup import PROJECT_ROOT

    source = (PROJECT_ROOT / "MAIN" / filename).read_text(encoding="utf-8")
    assert "windows\\setup.bat" not in source.lower()
    if filename == "run_vision.bat":
        assert "КОМАНДЫ ОБУЧЕНИЯ" in source
        assert "vision_eval\\train.py" in source and "vision_eval\\predict.py" in source
