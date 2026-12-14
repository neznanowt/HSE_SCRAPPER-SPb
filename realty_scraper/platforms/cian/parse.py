"""Parse Cian resale listings and catalog pagination."""

import json
import re
from urllib.parse import parse_qs, urljoin, urlsplit

from ...models import ListingClosed, PageReady, ParsedItem, ParseError, PhotoRef, SearchCard
from ..html import document, first, text, visible_text
from ...utils import clean_text, parse_float, parse_floor, parse_int

PLATFORM = "cian"
ORIGIN = "https://spb.cian.ru"
SEARCH = ORIGIN + "/kupit-kvartiru-vtorichka/"


SEARCH_READY = PageReady('article a[href*="/sale/flat/"], [data-name="CardComponent"] a[href*="/sale/flat/"]')
ITEM_READY = PageReady('[data-name="Gallery"] img[src], [data-name="GalleryInnerComponent"] img[src]',
                       ('"offer"',), require_heading=True,
                       terminal_selector='[data-name="OfferUnpublished"], [data-name="OfferRemoved"]')


def listing_id(url):
    parts = urlsplit(url)
    match = re.fullmatch(r"/sale/flat/(\d+)/?", parts.path)
    if parts.scheme == "https" and parts.netloc == "spb.cian.ru" and match:
        return match[1]
    return None


def parse_search(html, page_url, page_number):
    tree = document(html)
    cards = {}
    for article in tree.xpath('//article | //*[@data-name="CardComponent"]'):
        for link in article.iterfind(".//a[@href]"):
            href = link.get("href")
            if "/sale/flat/" not in href:
                continue
            lid = listing_id(urljoin(page_url, href))
            if lid:
                cards[lid] = SearchCard(lid, f"{ORIGIN}/sale/flat/{lid}/")
                break
    if not cards:
        raise ParseError("Выдача Циана не содержит распознаваемых карточек")
    next_url = None
    for link in tree.xpath('//a[@href and contains(concat(" ", normalize-space(@rel), " "), " next ")]'
                           ' | //*[contains(@data-name,"Pagination")]//a[@href]'):
        url = urljoin(page_url, link.get("href"))
        parts = urlsplit(url)
        if (parts.scheme == "https" and parts.netloc == "spb.cian.ru"
                and parts.path in ("/cat.php", urlsplit(SEARCH).path)
                and parse_qs(parts.query).get("p") == [str(page_number + 1)]):
            next_url = url
            break
    return list(cards.values()), next_url


def _offer(tree, lid):
    # Ignore recommended offers embedded alongside the requested listing.
    decoder = json.JSONDecoder()
    for script in tree.iter("script"):
        data = script.text or ""
        for match in re.finditer(r'"offer"\s*:\s*(?=\{)', data):
            try:
                offer, _ = decoder.raw_decode(data, match.end())
            except ValueError:
                continue
            if str(offer.get("id")) == lid and isinstance(offer.get("photos"), list):
                return offer
    return {}


def _gallery(tree, offer):
    photos = []
    seen = set()
    entries = offer.get("photos")
    if entries is None:
        entries = [{"fullUrl": img.get("src")} for img in tree.xpath(
            '//*[@data-name="Gallery" or @data-name="GalleryInnerComponent"]//img[@src]')]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        url = entry.get("fullUrl") or entry.get("thumbnailUrl")
        if not isinstance(url, str):
            continue
        url = urljoin(ORIGIN, url)
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.scheme != "https" or not any(host == h or host.endswith("." + h)
                                               for h in ("cdn-cian.ru", "cian.ru")):
            continue
        if url not in seen:
            kind = "layout" if entry.get("isLayout") is True else "photo"
            photos.append(PhotoRef(len(photos), url, url, kind))
            seen.add(url)
    expected = re.search(r"Фотографии\s*\((\d+)\)", visible_text(tree), re.I)
    if (not photos or (expected and len(photos) < int(expected[1]))
            or (offer and len(photos) < len(entries)) or (not offer and not expected)):
        raise ParseError("Полнота галереи не подтверждена")
    return photos


def parse_item(html, url):
    lid = listing_id(url)
    if not lid:
        raise ParseError("Неизвестный URL квартиры Циана")
    tree = document(html)
    title = text(tree.find(".//h1"))
    if first(tree, './/*[@data-name="OfferUnpublished"]', './/*[@data-name="OfferRemoved"]') is not None:
        raise ListingClosed("Объявление снято с публикации")
    offer = _offer(tree, lid)
    raw = {}
    for node in tree.xpath('//*[@data-name="ObjectFactoidsItem" or @data-name="OfferSummaryInfoItem" or '
                           '@data-name="OfferSummaryInfoRow" or @data-name="GeneralInfoSectionRowComponent"]'):
        tokens = [t.strip() for t in node.itertext() if t.strip()]
        if len(tokens) >= 2:
            raw[tokens[0].rstrip(":")] = clean_text(" ".join(tokens[1:]))
    terms = offer.get("bargainTerms") or {}
    if not isinstance(terms, dict):
        raise ParseError("Неизвестный формат цены Циана")
    price_text = text(first(tree, './/*[@data-testid="price-amount"]', './/*[@data-mark="MainPrice"]',
                            './/*[@data-name="Price"]'))
    if terms.get("currency") not in (None, "rur", "rub") or (price_text and re.search(r"[$€]", price_text)):
        raise ParseError("Цена указана не в рублях")
    price = parse_int(terms.get("price") or price_text)
    area = parse_float(offer.get("totalArea") or raw.get("Общая площадь") or raw.get("Общая"))
    if not title or not price or price <= 0 or not area or area <= 0:
        raise ParseError("В карточке не найдены заголовок, цена или общая площадь")
    geo = offer.get("geo") or {}
    if not isinstance(geo, dict):
        raise ParseError("Неизвестный формат адреса Циана")
    coords = geo.get("coordinates") or {}
    coords = coords if isinstance(coords, dict) else {}
    building = offer.get("building")
    building = building if isinstance(building, dict) else {}
    address = text(first(tree, './/*[@itemprop="address"]', './/*[@data-name="Geo"]'))
    parts = geo.get("address")
    address_parts = [clean_text(p.get("fullName") or p.get("name"))
                     for p in (parts if isinstance(parts, list) else []) if isinstance(p, dict)]
    if any(address_parts):
        address = ", ".join(p for p in address_parts if p)
    elif not address and isinstance(geo.get("userInput"), str) and geo["userInput"]:
        address = geo["userInput"]
    if address and "ленинградская область" in address.casefold():
        raise ParseError("Адрес находится в Ленинградской области")
    floor, floors = parse_floor(raw.get("Этаж"))
    housing = (raw.get("Тип жилья") or "").casefold()
    category = offer.get("category")
    secondary = None
    if "вторич" in housing:
        secondary = True
    elif "новострой" in housing or category == "newBuildingFlatSale":
        secondary = False
    studio = "студи" in title.casefold()
    rooms = re.search(r"(\d+)\s*[-–]?\s*(?:комн|к[. -])", title, re.I)
    photos = _gallery(tree, offer)
    fields = dict(listing_id=lid, url=url, title=title, price=price, area_total=area,
                  price_per_m2=round(price / area, 2), address=address,
                  lat=coords.get("lat"), lon=coords.get("lng"), floor=parse_int(offer.get("floor")) or floor,
                  floors_total=floors or parse_int(building.get("floorsCount")),
                  rooms=0 if studio else parse_int(offer.get("roomsCount") or (rooms[1] if rooms else None)),
                  is_studio=studio, area_living=parse_float(offer.get("livingArea") or raw.get("Жилая площадь")),
                  area_kitchen=parse_float(offer.get("kitchenArea") or raw.get("Площадь кухни")),
                  renovation=raw.get("Ремонт"), house_type=raw.get("Тип дома"),
                  build_year=parse_int(raw.get("Год постройки")), params_json=raw,
                  is_apartments="апартамент" in title.casefold(), is_share=bool(re.search(r"\bдол[яию]", title, re.I)),
                  is_secondary=secondary,
                  description=offer.get("description") or text(tree.find('.//*[@data-name="Description"]')),
                  parser_version="cian-2", photo_count=sum(p.kind == "photo" for p in photos),
                  layout_count=sum(p.kind == "layout" for p in photos))
    return ParsedItem(fields, photos, source="cian_offer" if offer else "dom")
