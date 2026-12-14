"""Extract Avito search cards and use JSON-LD to fill gaps in the HTML."""

from __future__ import annotations

import json
from urllib.parse import urlsplit

from ...models import SearchCard, SearchPage
from ...utils import clean_text, parse_int
from ..html import document, first, text, visible_text
from .urls import absolute, id_from_url

EMPTY_MARKERS = ("ничего не найдено", "объявлений не найдено")


def _in_region(href: str, host: str, region: str) -> bool:
    parts = urlsplit(href)
    if parts.scheme not in ("", "http", "https"):
        return False
    if parts.netloc and parts.netloc.removeprefix("www.") != host:
        return False
    path = parts.path.strip("/").split("/")
    if len(path) < 3 or path[1] != "kvartiry":
        return False
    # Municipal districts can share a parent city in the URL.
    return path[0] == region or (region == "sankt-peterburg" and path[0].startswith(region + "_"))


def _card_price(el) -> int | None:
    meta = el.find('.//meta[@itemprop="price"]')
    if meta is not None and meta.get("content"):
        v = parse_int(meta.get("content"))
        if v:
            return v
    for marker in ("item-price-value", "item-price"):
        node = el.find(f'.//*[@data-marker="{marker}"]')
        if node is not None:
            v = parse_int(node.get("content") or text(node))
            if v:
                return v
    return None


def _jsonld_offers(tree) -> tuple[list[dict], int | None]:
    offers, total = [], None
    for s in tree.findall('.//script[@type="application/ld+json"]'):
        try:
            data = json.loads(s.text or "")
        except (ValueError, TypeError):
            continue
        nodes = data.get("@graph", [data]) if isinstance(data, dict) else data
        for node in nodes if isinstance(nodes, list) else []:
            agg = node.get("offers") if isinstance(node, dict) else None
            if isinstance(agg, dict) and agg.get("@type") == "AggregateOffer":
                total = total or parse_int(agg.get("offerCount"))
                offers.extend(o for o in agg.get("offers") or [] if isinstance(o, dict))
    return offers, total


def parse_search_page(html: str, base_url: str, region_slug: str) -> SearchPage:
    tree = document(html)
    host = urlsplit(base_url).netloc.removeprefix("www.")
    for carousel in tree.findall('.//*[@data-marker="itemsCarousel"]'):
        carousel.drop_tree()
    catalog = tree.find('.//*[@data-marker="catalog-serp"]')
    scope = catalog if catalog is not None else tree
    selector = './/*[@data-marker="item"][@data-item-id]'
    elements = scope.findall(selector)
    total = parse_int(text(tree.find('.//*[@data-marker="page-title/count"]')))

    cards: list[SearchCard] = []
    seen: set[str] = set()
    foreign = 0
    for el in elements:
        lid = el.get("data-item-id")
        a = first(el, './/a[@data-marker="item-title"][@href]', './/a[@itemprop="url"][@href]', './/a[@href]')
        href = a.get("href") if a is not None else None
        if not href or not _in_region(href, host, region_slug):
            foreign += 1
            continue
        if not lid or not lid.isdecimal() or lid in seen:
            continue
        seen.add(lid)
        title_node = el.find('.//*[@itemprop="name"]')
        cards.append(SearchCard(
            listing_id=lid,
            url=absolute(base_url, href),
            title=text(title_node if title_node is not None else a),
            price=_card_price(el),
            date_label=text(el.find('.//*[@data-marker="item-date"]')),
            address_raw=text(el.find('.//*[@data-marker="item-address"]')),
        ))

    # Skip the embedded JSON-LD list when the visible cards already have all fields.
    need_ld = total is None or not cards or any(not c.title or not c.price for c in cards)
    offers, ld_total = _jsonld_offers(tree) if need_ld else ([], None)
    by_id = {}
    for o in offers:
        url = o.get("url")
        if not isinstance(url, str):
            continue
        lid = id_from_url(url)
        if lid and _in_region(url, host, region_slug):
            by_id[lid] = o
    if cards:
        for c in cards:
            o = by_id.get(c.listing_id)
            if o:
                c.price = c.price or parse_int(o.get("price"))
                c.title = c.title or clean_text(o.get("name"))
    else:
        catalog_ids = ({id_from_url(a.get("href")) for a in catalog.iterfind(".//a[@href]")}
                       if catalog is not None else None)
        for lid, o in by_id.items():
            if catalog_ids is not None and lid not in catalog_ids:
                continue
            cards.append(SearchCard(listing_id=lid, url=absolute(base_url, o["url"]),
                                    title=clean_text(o.get("name")), price=parse_int(o.get("price"))))

    nxt = tree.find('.//*[@data-marker="pagination-button/nextPage"]')
    has_next = nxt is not None and "disabled" not in nxt.attrib and nxt.get("aria-disabled") != "true"
    text_low = visible_text(tree).lower() if not cards else ""
    empty = not cards and any(m in text_low for m in EMPTY_MARKERS)
    if total is None:
        total = ld_total if ld_total is not None else (0 if empty else None)
    # A next button may belong to another city. Preserve uncertain totals for the range check.
    extra_only = (catalog is not None and not elements and not cards
                  and catalog.find(".//a[@href]") is None and tree.find(selector) is not None)
    return SearchPage(total_count=total, cards=cards, has_next=has_next and not extra_only,
                      foreign_skipped=foreign, empty=empty or extra_only)
