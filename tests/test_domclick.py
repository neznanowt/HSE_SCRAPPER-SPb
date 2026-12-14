"""Exercise Domclick parsing and resume behavior using in-memory page responses."""

import gzip
import json
from contextlib import closing

import pytest

from realty_scraper import cli, db, pipeline, progress
from realty_scraper.models import DeadlineReached, FetchResult, ParseError
from realty_scraper.platforms.domclick import parse as dom
from realty_scraper.utils import now_msk

NEXT = dom.SEARCH + "?page=2"


def card(lid):
    return dom.ORIGIN + f"/card/sale__flat__{lid}/"


def listing(lid=120001, **overrides):
    data = {"id": lid, "name": "Квартира", "price_info": {"price": {"value": 8_000_000, "currency": "RUB"}},
            "object_info": {"rooms": 2, "area": 40, "floor": 3, "floors": 6, "market_type": "secondary",
                            "address": {"display_name": "Санкт-Петербург, Тестовая улица"}},
            "photos": ["https://images.dmclk.ru/synthetic"], "photos_count": 1}
    return dict(data, **overrides)


def script(obj, kind="application/json"):
    return f'<script type="{kind}">' + json.dumps(obj, ensure_ascii=False) + "</script>"


def results(*ids, more=False):
    links = "".join(f'<a href="{card(i)}?track=2">объявление</a>' for i in ids)
    return links + ('<a rel="next" href="?page=2#top">Вперёд</a>' if more else "")


def test_search_canonical_urls_and_pagination():
    html = (results(120001, 120001, 120002, more=True)
            + '<a href="https://invalid.test/card/sale__flat__123456/">чужой домен</a>'
            + '<a href="/card/rent__flat__111222/">аренда</a>'
            + '<a href="https://invalid.test/pokupka/kvartiry/vtorichka?page=2">2</a>')
    found, nxt = dom.parse_search(html, dom.SEARCH, 1)
    assert [(x.listing_id, x.url) for x in found] == [(str(i), card(i)) for i in [120001, 120002]]
    assert nxt == NEXT
    assert dom.parse_search(results(120003), NEXT, 2)[1] is None
    with pytest.raises(ParseError):
        dom.parse_search(results(120001) + '<button aria-label="Следующая страница"></button>', dom.SEARCH, 1)
    with pytest.raises(ParseError):
        dom.parse_search(results(120001) + '<a rel="next" href="?page=3">3</a>', dom.SEARCH, 1)
    with pytest.raises(ParseError):
        dom.parse_search(results(120001) + '<a rel="next" href="https://invalid.test/">2</a>', dom.SEARCH, 1)


@pytest.mark.parametrize("kind", ["application/json", "application/json; charset=utf-8", "state"])
def test_match_nested_offer_by_id(kind):
    raw = {"recommendations": [listing(120002)], "props": {"data": [listing()]}}
    body = (script(raw, kind) if kind != "state" else
            "<script>window.__INITIAL_STATE__ = " + json.dumps(raw) + ";</script>")
    # A shorter JSON-LD preview can appear before the full offer.
    earlier = script({"productID": 120001, "image": ["https://images.dmclk.ru/0"]}, "application/ld+json")
    item = dom.parse_item(earlier + body, card(120001))
    fields = item.listing
    assert (fields["listing_id"], fields["price"], fields["price_per_m2"]) == ("120001", 8_000_000, 200_000)
    assert (fields["area_total"], fields["floor"], fields["floors_total"]) == (40, 3, 6)
    assert fields["is_secondary"] is True


def test_standard_json_ld():
    data = {"@graph": [{"@type": "Apartment", "url": card(120001), "name": "Студия",
                        "offers": [{"price": 7_000_000, "priceCurrency": "RUB"}],
                        "address": {"addressLocality": "Санкт-Петербург", "streetAddress": "Тестовая"},
                        "floorSize": {"value": 35}, "image": ["https://images.dmclk.ru/0"], "photos_count": 1}]}
    item = dom.parse_item(script(data, "application/ld+json"), card(120001))
    assert item.listing["area_total"] == 35 and item.listing["price"] == 7_000_000


@pytest.mark.parametrize("bad", [
    listing(120002), listing(url=card(120002)), listing(photos_count=2),
    listing(price_info={"price": 8000, "currency": "USD"}),
    listing(object_info={"area": 40, "address": "Ленинградская область"}),
    listing(object_info={"area": 0, "address": "Санкт-Петербург"}),
])
def test_bad_card_is_not_accepted(bad):
    with pytest.raises(ParseError):
        dom.parse_item(script(bad), card(120001))


@pytest.fixture
def offline(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("data_dir: tmp\n", encoding="utf-8")
    replies = {}
    calls = []

    class LocalSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def fetch(self, url, wait_selector=None):
            calls.append(url)
            assert wait_selector
            reply = replies[url]
            if isinstance(reply, Exception):
                raise reply
            html, status, *redirect = reply
            return FetchResult(url, redirect[0] if redirect else url, status, html, "", now_msk(), .01)

    monkeypatch.setattr(pipeline, "BrowserSession", lambda *args: LocalSession())
    args = ["-c", str(cfg), "daily-all", "--platform", "domclick", "--no-photos"]
    return args, tmp_path / "tmp" / "realty.sqlite", replies, calls


def test_domclick_resume_page_then_items_then_finish(offline):
    args, path, pages, calls = offline
    pages[dom.SEARCH] = (results(120001, 120001, more=True), 200)
    pages[NEXT] = DeadlineReached()
    assert cli.main(args + ["--fresh"]) == cli.EXIT_PARTIAL
    with closing(db.read_only(path)) as con:
        assert progress.pending_stages(con) == {"domclick": "search"}
        assert con.execute("SELECT next_url FROM catalog_scans").fetchone()[0] == NEXT
        assert con.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 1

    calls.clear()
    pages[NEXT] = (results(120001, 120002, 120003), 200)
    pages[card(120001)] = (script(listing()), 200)
    pages[card(120002)] = ("Нет объявления", 410)
    pages[card(120003)] = (script(listing(120004)), 200, card(120004))
    assert cli.main(args + ["--resume"]) == cli.EXIT_PARTIAL
    assert calls[0] == NEXT and dom.SEARCH not in calls
    with closing(db.read_only(path)) as con:
        assert progress.pending_stages(con) == {"domclick": "items"}
        assert con.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 3
        assert con.execute("SELECT COUNT(*) FROM listings WHERE status='removed'").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(last_parsed_at) FROM listings").fetchone()[0] == 1
        assert con.execute("SELECT kind FROM errors").fetchone()[0] == "id_mismatch"
        raw = con.execute("SELECT raw_path FROM listings WHERE listing_id='120001'").fetchone()[0]
        with gzip.open(path.parent / raw, "rt", encoding="utf-8") as source:
            assert source.read() == pages[card(120001)][0]

    calls.clear()
    pages[card(120003)] = (script(listing(120003)), 200)
    assert cli.main(args + ["--resume"]) == cli.EXIT_OK
    assert calls == [card(120003)]
    with closing(db.read_only(path)) as con:
        assert con.execute("SELECT COUNT(last_parsed_at) FROM listings").fetchone()[0] == 2
        assert not progress.pending_stages(con)
    calls.clear()
    assert cli.main(args + ["--resume"]) == cli.EXIT_OK and not calls


@pytest.mark.parametrize("html,status", [("Unauthorized", 401), ("Forbidden", 403), ("Slow down", 429),
                                         ('<script src="/__qrator/qauth_example"></script>', 200)])
def test_access_denied_preserves_position(offline, html, status):
    args, path, pages, calls = offline
    pages[dom.SEARCH] = (results(120001), 200)
    pages[card(120001)] = (html, status)
    assert cli.main(args + ["--fresh"]) == cli.EXIT_BLOCKED
    assert calls == [dom.SEARCH, card(120001)]
    with closing(db.read_only(path)) as con:
        assert progress.pending_stages(con) == {"domclick": "items"}
        assert con.execute("SELECT kind FROM errors").fetchone()[0] == "blocked"
        assert con.execute("SELECT COUNT(last_parsed_at) FROM listings").fetchone()[0] == 0


@pytest.mark.parametrize("body,expected", [
    ('<script src="/__qrator/qauth_example"></script>', "проверки браузера"),
    ("<h1>Unauthorized</h1>", "требуется ли вход"),
])
def test_first_page_401_keeps_cursor_and_explains_reason(offline, body, expected):
    args, path, pages, calls = offline
    pages[dom.SEARCH] = (body, 401)
    assert cli.main(args + ["--fresh"]) == cli.EXIT_BLOCKED
    assert calls == [dom.SEARCH]
    with closing(db.read_only(path)) as con:
        assert progress.pending_stages(con) == {"domclick": "search"}
        assert con.execute("SELECT next_page FROM catalog_scans").fetchone()[0] == 1
        assert not con.execute("SELECT 1 FROM listings").fetchone()
        error = con.execute("SELECT stage,kind,message FROM errors").fetchone()
        assert tuple(error[:2]) == ("search", "blocked")
        assert "страница 1, HTTP 401" in error["message"] and expected in error["message"]
    # Only an explicit resume may revisit the page after access is denied.
    pages[dom.SEARCH] = (results(120001), 200)
    pages[card(120001)] = (script(listing()), 200)
    assert cli.main(args + ["--resume"]) == cli.EXIT_OK
    assert calls == [dom.SEARCH, dom.SEARCH, card(120001)]
