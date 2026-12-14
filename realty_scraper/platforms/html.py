"""Shared helpers for parsing each HTML document once."""

from lxml import etree, html

from ..models import ParseError
from ..utils import clean_text


def document(source: str):
    try:
        # Use a parser per call so concurrent platform workers do not share parser state.
        return html.document_fromstring(source, parser=html.HTMLParser(no_network=True, collect_ids=False))
    except (etree.ParserError, etree.XMLSyntaxError, ValueError) as exc:
        raise ParseError("Пустой или некорректный HTML") from exc


def first(root, *paths):
    """Try selectors in priority order, accepting even a matching element without children."""
    for path in paths:
        node = root.find(path)
        if node is not None:
            return node
    return None


def text(node):
    return clean_text(" ".join(node.itertext())) if node is not None else None


def visible_text(root):
    # Embedded scripts may contain text from unrelated listings.
    return " ".join(root.xpath("//text()[not(parent::script or parent::style or parent::template)]"))
