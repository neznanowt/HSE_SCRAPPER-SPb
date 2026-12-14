"""Validate Domclick listings, region and pagination before saving any details."""

import json
import re
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit

from ...models import PageReady, ParsedItem, ParseError, PhotoRef, SearchCard
from ...utils import clean_text, parse_float, parse_int
from ..html import document, text

PLATFORM = "domclick"
ORIGIN = "https://spb.domclick.ru"
SEARCH = ORIGIN + "/pokupka/kvartiry/vtorichka"
HOSTS = {"domclick.ru", "spb.domclick.ru"}
# A temporary 401 may navigate on its own. Wait in the same tab without issuing another request.
_INTERIM = 'script[src*="/__qrator/qauth_"]'
SEARCH_READY = PageReady('a[href*="/card/sale__flat__"]', interim_401_selector=_INTERIM)
ITEM_READY = PageReady(script_markers=('"photos"', '"image"'), require_heading=True, interim_401_selector=_INTERIM)
_STATE = re.compile(r"^\s*(?:window\.)?__INITIAL_STATE__\s*=\s*")
_CARD_PATH = re.compile(r"/card/sale__flat__(\d+)/?")


def listing_id(url):
    parts = urlsplit(url)
    match = _CARD_PATH.fullmatch(parts.path)
    if parts.scheme == "https" and parts.netloc in HOSTS and match:
        return match[1]
    return None


def parse_search(html, page_url, page_number):
    tree = document(html)
    cards = {}
    next_page = None
    target = str(page_number + 1)
    for link in tree.xpath('//a[@href] | //link[@rel="next"][@href]'):
        href = link.get("href")
        if "/card/sale__flat__" in href:
            url = urljoin(page_url, href)
            lid = listing_id(url)
            if lid and lid not in cards:
                parts = urlsplit(url)
                cards[lid] = SearchCard(lid, urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")))
            continue
        if not href or href.startswith("#") or link.get("aria-disabled") == "true":
            continue
        explicit = "next" in link.get("rel", "").split()
        if not explicit and text(link) != target and link.get("aria-label") != target:
            continue
        parts = urlsplit(urljoin(page_url, href))
        if (parts.scheme != "https" or parts.netloc != urlsplit(SEARCH).netloc
                or parts.path.rstrip("/") != urlsplit(SEARCH).path):
            if explicit:
                raise ParseError("Следующая страница ведёт за пределы каталога Домклика")
            continue
        # Validate the next page number before following a pagination link.
        params = parse_qs(parts.query)
        number = params.get("page") or params.get("p")
        candidate = parts._replace(fragment="").geturl()
        if number and number != [target]:
            if explicit:
                raise ParseError("Нарушена нумерация страниц Домклика")
            continue
        if candidate == urlsplit(page_url)._replace(fragment="").geturl():
            if explicit:
                raise ParseError("Ссылка на следующую страницу ведёт на текущую страницу Домклика")
            continue
        if explicit or not next_page:
            next_page = candidate
    if not cards:
        raise ParseError("В выдаче Домклика не найдены ссылки на квартиры")
    if not next_page and tree.xpath('//button[not(@disabled) and not(@aria-disabled="true") and '
                                    '(@rel="next" or @aria-label="Следующая страница")]'):
        raise ParseError("В выдаче Домклика есть кнопка продолжения без доступной ссылки")
    return list(cards.values()), next_page


def _objects(value):
    # Use an explicit stack for deeply nested JSON and skip scalar values.
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            yield node
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        stack.extend(v for v in reversed(children) if isinstance(v, (dict, list)))


def _offer(tree, lid):
    fallback = None
    for script in tree.iter("script"):
        raw = script.text or ""
        if lid not in raw or ('"photos"' not in raw and '"image"' not in raw):
            continue
        kind = script.get("type", "").split(";")[0].strip().lower()
        if kind not in ("application/json", "application/ld+json"):
            # Read only the assigned JSON literal. Never evaluate page scripts in Python.
            match = _STATE.match(raw)
            if not match:
                continue
            raw = raw[match.end():].strip().removesuffix(";")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            continue
        for obj in _objects(data):
            if not (isinstance(obj.get("photos"), list) or isinstance(obj.get("image"), list)):
                continue
            identifier = obj.get("id") or obj.get("productID")
            address = obj.get("url") or obj.get("@id")
            try:
                linked = listing_id(urljoin(ORIGIN, address)) if isinstance(address, str) else None
            except ValueError:
                continue
            if (identifier is None and not linked) or (identifier is not None and str(identifier) != lid):
                continue
            if linked and linked != lid:
                continue
            # The same listing may appear as both a short JSON-LD summary and a full record.
            if (isinstance(obj.get("photos"), list) and obj["photos"]
                    and any(k in obj for k in ("price_info", "offers", "price"))):
                return obj
            if fallback is None or obj.get("photos_count") is not None:
                fallback = obj
    if fallback is not None:
        return fallback
    raise ParseError("В HTML нет данных карточки с запрошенным ID Домклика")


def parse_item(html, url):
    lid = listing_id(url)
    if not lid:
        raise ParseError("Неизвестный адрес карточки Домклик")
    tree = document(html)
    obj = _offer(tree, lid)
    details = obj.get("object_info") or obj.get("object") or obj
    if not isinstance(details, dict):
        raise ParseError("Неизвестный формат характеристик квартиры")
    title = text(tree.find(".//h1")) or clean_text(obj.get("name"))
    terms = obj.get("price_info") or obj.get("offers") or obj
    if isinstance(terms, list) and len(terms) == 1:
        terms = terms[0]
    if not isinstance(terms, dict):
        raise ParseError("Неизвестный формат цены")
    value = terms.get("price")
    currency = terms.get("priceCurrency") or terms.get("currency")
    if isinstance(value, dict):
        currency = value.get("currency") or currency
        value = value.get("value")
    if currency and str(currency).upper() not in ("RUB", "RUR", "₽"):
        raise ParseError("Цена не в рублях")
    price = parse_int(value)
    size = details.get("area") or details.get("floorSize")
    area = parse_float(size.get("value") if isinstance(size, dict) else size)
    address = details.get("address") or obj.get("address")
    if isinstance(address, dict):
        address = address.get("display_name") or ", ".join(
            str(address[key]) for key in ("addressLocality", "streetAddress") if address.get(key))
    if not isinstance(address, str) or "санкт-петербург" not in address.casefold() or "ленинградская область" in address.casefold():
        raise ParseError("Адрес квартиры в Санкт-Петербурге не подтверждён")
    if not title or not price or price <= 0 or not area or area <= 0:
        raise ParseError("Не удалось проверить заголовок, цену и площадь")
    entries = obj.get("photos", obj.get("image"))
    if not isinstance(entries, list):
        raise ParseError("Неизвестный формат галереи")
    photos = []
    seen = set()
    for entry in entries:
        meta = entry if isinstance(entry, dict) else {}
        src = (meta.get("url") or meta.get("contentUrl")) if isinstance(entry, dict) else entry
        if not isinstance(src, str):
            raise ParseError("Неизвестный формат ссылки на изображение")
        parts = urlsplit(urljoin(ORIGIN, src))
        host = parts.hostname or ""
        if parts.scheme != "https" or not any(host == d or host.endswith("." + d) for d in ("domclick.ru", "dmclk.ru")):
            raise ParseError("Неизвестный источник изображения")
        src = parts.geturl()
        if src in seen:
            raise ParseError("Повтор URL в галерее: требуется сверка позиций")
        seen.add(src)
        kind = "layout" if meta.get("is_layout") is True or meta.get("type") == "layout" else "photo"
        photos.append(PhotoRef(len(photos), src, src, kind))
    count = obj.get("photos_count")
    if not photos or (count is not None and parse_int(count) != len(photos)):
        raise ParseError("Количество изображений не совпадает с галереей")
    if "photos" not in obj and count is None:
        raise ParseError("Для массива image не указано полное число кадров")
    coords = details.get("coordinates") or details.get("geo") or {}
    coords = coords if isinstance(coords, dict) else {}
    renovation = details.get("renovation")
    market = details.get("market_type")
    fields = dict(listing_id=lid, url=url, title=title, price=price, area_total=area,
                  price_per_m2=round(price / area, 2), address=address, rooms=parse_int(details.get("rooms")),
                  is_secondary=(market == "secondary") if market in ("secondary", "primary") else None,
                  is_apartments=details.get("is_apartment") if isinstance(details.get("is_apartment"), bool) else None,
                  area_living=parse_float(details.get("living_area")), area_kitchen=parse_float(details.get("kitchen_area")),
                  floor=parse_int(details.get("floor")), floors_total=parse_int(details.get("floors")),
                  build_year=parse_int(details.get("build_year")), renovation=renovation if isinstance(renovation, str) else None,
                  lat=parse_float(coords.get("lat") or coords.get("latitude")),
                  lon=parse_float(coords.get("lon") or coords.get("longitude")),
                  description=clean_text(obj.get("description")), parser_version="domclick-2",
                  photo_count=sum(p.kind == "photo" for p in photos), layout_count=sum(p.kind == "layout" for p in photos))
    return ParsedItem(fields, photos, source="domclick_json")
