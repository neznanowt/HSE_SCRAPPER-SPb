"""Detect access restrictions and save HTML for offline parsing."""

import gzip
from pathlib import Path
from urllib.parse import urlsplit

from ..models import FetchResult


def access_denied(page: FetchResult) -> bool:
    """Some sites return a verification page with HTTP 200."""
    title = (page.title or "").casefold()
    return (page.status in (401, 403, 429, 439)
            or "captcha" in urlsplit(page.final_url).path.casefold()
            or any(t in title for t in ("captcha", "доступ ограничен", "проверка браузера"))
            or "/__qrator/qauth_" in page.html or "servicepipe.tech/static/checkjs/" in page.html)


def save_html(path: Path, html: str):
    """Replace the final archive only after the compressed stream closes successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    try:
        with gzip.open(pending, "wb", compresslevel=2) as output:
            output.write(html.encode("utf-8"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
