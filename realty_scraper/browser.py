"""Manage a dedicated browser tab and time each navigation separately from pacing."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

from .config import BrowserConfig, PacingConfig
from .models import BrowserClosed, BrowserUnavailable, CollectionInterrupted, DeadlineReached, FetchResult, PageReady
from .utils import now_msk

log = logging.getLogger("realty")

# Capture the URL, status and HTML together. A client-side redirect can replace the initial document.
_READY = """({selector, markers, heading, expectedId, terminal, interim401, initialStatus}) => {
    const status = performance.getEntriesByType('navigation')[0]?.responseStatus || initialStatus;
    if (/captcha|доступ ограничен|ошибка 404/i.test(document.title) || /captcha/i.test(location.pathname))
        return true;
    if (initialStatus === 401 && status === 401 && interim401 && document.querySelector(interim401))
        return false;
    if (status >= 400 || /проверка браузера/i.test(document.title) || (terminal && document.querySelector(terminal))
        || document.querySelector('script[src*="servicepipe.tech/static/checkjs/"],script[src*="/__qrator/qauth_"]'))
        return true;
    const title = document.querySelector("h1")?.textContent.trim();
    if (title && /^(объявление не посмотреть|ничего не найдено|объявлений не найдено)$/i.test(title))
        return true;
    if (heading && !title) return false;
    if (selector && document.querySelector(selector)) return true;
    if (markers.length) {
        for (const script of document.scripts) {
            const data = script.textContent;
            if ((!expectedId || data.includes(expectedId)) && markers.some(marker => data.includes(marker)))
                return true;
        }
    }
    return false;
}"""
_SNAPSHOT = """() => ({
    html: (document.doctype ? new XMLSerializer().serializeToString(document.doctype) : "")
          + document.documentElement.outerHTML,
    title: document.title, url: location.href,
    status: performance.getEntriesByType('navigation')[0]?.responseStatus
})"""
_TRY_SNAPSHOT = "(args) => (!args || (" + _READY + ")(args)) ? (" + _SNAPSHOT + ")() : null"


class FetchError(Exception):
    pass


def _proxy(proxy: str | None) -> dict | None:
    if not proxy:
        return None
    p = urlsplit(proxy)
    out = {"server": f"{p.scheme}://{p.hostname}:{p.port}" if p.port else f"{p.scheme}://{p.hostname}"}
    if p.username:
        out["username"] = p.username
        out["password"] = p.password or ""
    return out


def find_chrome() -> str | None:
    cands: list[Path] = []
    if os.name == "nt":
        for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                cands.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
    elif sys.platform == "darwin":
        cands.append(Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
    for name in ("google-chrome", "google-chrome-stable", "chrome", "chromium", "chromium-browser"):
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
    return next((str(c) for c in cands if c.exists()), None)


def default_profile_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
    return Path(base) / "AvitoScraperChrome" if base else Path.home() / ".avito-scraper-chrome"


def chrome_is_listening(cdp_url: str, timeout: float = 1.5) -> bool:
    """Check the local Chrome endpoint without routing the request through a proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(cdp_url.rstrip("/") + "/json/version", timeout=timeout) as r:
            return "Browser" in json.loads(r.read().decode() or "{}")
    except (OSError, ValueError):
        return False


def start_chrome(bcfg: BrowserConfig, url: str = "about:blank") -> None:
    """Start Chrome with a dedicated profile that can outlive the collector."""
    exe = bcfg.chrome_path or find_chrome()
    if not exe:
        raise BrowserUnavailable("Не нашёл Google Chrome. Установите его или укажите путь в config.yaml: "
                                 "browser.chrome_path")
    port = urlsplit(bcfg.cdp_url).port or 9222
    profile = Path(bcfg.connect_profile_dir) if bcfg.connect_profile_dir else default_profile_dir()
    profile.mkdir(parents=True, exist_ok=True)
    args = [exe, f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
            "--no-first-run", "--no-default-browser-check", *bcfg.chrome_args, url]
    kw: dict = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    log.info("Запускаю Chrome для сборщика: профиль %s, порт %d", profile, port)
    try:
        subprocess.Popen(args, **kw)
    except OSError as exc:
        raise BrowserUnavailable("Не удалось открыть Google Chrome. Проверьте установку браузера "
                                 "и путь browser.chrome_path в config.yaml.") from exc
    for _ in range(60):
        if chrome_is_listening(bcfg.cdp_url):
            return
        time.sleep(0.5)
    raise BrowserUnavailable(
        f"Chrome запустился, но не отвечает на {bcfg.cdp_url}. Возможно, окно с этим профилем уже открыто "
        "без порта отладки — закройте все окна Chrome сборщика и запустите снова.")


class BrowserSession:
    def __init__(self, bcfg: BrowserConfig, pacing: PacingConfig, profile_dir: Path, deadline: float | None = None):
        self.bcfg = bcfg
        self.pacing = pacing
        self.profile_dir = Path(profile_dir)
        self.deadline = deadline
        self.standard_launch = False
        self.cancel_event = None
        self.connect = bcfg.mode == "connect"
        self._pw = None
        self._browser = None
        self.ctx = None
        self.page = None
        self._last_end: float | None = None
        self.pages_fetched = 0
        self.html_times = {"received": 0, "navigation_s": 0.0, "content_s": 0.0}
        # Leave resource loading unchanged when attaching to an existing browser.
        self._blocked_types = set() if self.connect else set(bcfg.block_resources or [])

    def __enter__(self):
        if self.bcfg.mode not in ("launch", "connect"):
            raise ValueError(f"browser.mode должен быть launch или connect, а не {self.bcfg.mode!r}")
        self._pw = sync_playwright().start()
        try:
            self._connect() if self.connect else self._launch()
        except Exception:
            self._pw.stop()
            raise
        return self

    def _launch(self):
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        kw = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.bcfg.headless,
            "locale": self.bcfg.locale,
            "timezone_id": self.bcfg.timezone,
            "viewport": {"width": self.bcfg.viewport_width, "height": self.bcfg.viewport_height},
        }
        ua = self.bcfg.user_agent
        if not self.standard_launch:
            kw["args"] = ["--disable-blink-features=AutomationControlled"]
            if not ua and self.bcfg.headless:
                ua = self._headless_ua()
        if self.bcfg.channel:
            kw["channel"] = self.bcfg.channel
        if ua:
            kw["user_agent"] = ua
        if self.bcfg.proxy:
            kw["proxy"] = _proxy(self.bcfg.proxy)
        self.ctx = self._pw.chromium.launch_persistent_context(**kw)
        self.ctx.set_default_navigation_timeout(self.bcfg.page_timeout_s * 1000)
        self.page = self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()
        if self._blocked_types:
            self.page.route("**/*", self._route)
        log.info("Браузер запущен (channel=%s, headless=%s)", self.bcfg.channel, self.bcfg.headless)

    def _connect(self):
        url = self.bcfg.cdp_url
        if not chrome_is_listening(url):
            if not self.bcfg.auto_start_chrome:
                raise BrowserUnavailable("Chrome сборщика не запущен. Для автоматического запуска "
                                         "включите browser.auto_start_chrome в config.yaml.")
            start_chrome(self.bcfg)
        try:
            self._browser = self._pw.chromium.connect_over_cdp(url, timeout=15_000)
        except PlaywrightError as e:
            raise BrowserUnavailable("Не удалось подключиться к Chrome сборщика. После остановки сбора "
                                     "закройте его отдельное окно и повторите запуск.") from e
        self.ctx = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
        self._new_tab()
        log.info("Подключился к Chrome (%s), работаю в отдельной вкладке", url)

    def _new_tab(self):
        self.page = self.ctx.new_page()
        self.page.set_default_navigation_timeout(self.bcfg.page_timeout_s * 1000)

    def __exit__(self, *exc):
        try:
            if self.connect:
                # The collector owns this tab only. Other workers may share the same Chrome process.
                if self.page is not None and not self.page.is_closed():
                    try:
                        self.page.close()
                    except PlaywrightError:
                        pass
            elif self.ctx:
                self.ctx.close()
        finally:
            if self._pw:
                self._pw.stop()

    def _headless_ua(self) -> str | None:
        try:
            b = self._pw.chromium.launch(headless=True, channel=self.bcfg.channel or None)
            ua = b.new_page().evaluate("navigator.userAgent")
            b.close()
            return ua.replace("HeadlessChrome", "Chrome")
        except PlaywrightError:
            return None

    def _route(self, route):
        if route.request.resource_type in self._blocked_types:
            route.abort()
        else:
            route.continue_()

    def _ensure_page(self):
        """Replace a closed tab, but respect the operator closing the entire browser."""
        if not self.connect:
            return
        if self._browser is not None and not self._browser.is_connected():
            raise BrowserClosed("Окно Chrome сборщика закрыто — сбор остановлен. Запустите его снова.")
        if self.page is None or self.page.is_closed():
            log.warning("Вкладку сборщика закрыли — открываю новую")
            self._new_tab()

    def sleep(self, seconds: float):
        if self.deadline is not None and time.monotonic() + seconds > self.deadline:
            raise DeadlineReached()
        if self.cancel_event is None:
            time.sleep(max(0.0, seconds))
        elif self.cancel_event.wait(max(0.0, seconds)):
            raise CollectionInterrupted("Совместный сбор остановлен")

    def _pace(self):
        p = self.pacing
        if self._last_end is not None:
            wait = random.uniform(p.delay_min_s, p.delay_max_s) - (time.monotonic() - self._last_end)
            if wait > 0:
                self.sleep(wait)
        if p.long_pause_every and self.pages_fetched and self.pages_fetched % p.long_pause_every == 0:
            pause = random.uniform(p.long_pause_min_s, p.long_pause_max_s)
            log.info("Длинная пауза %.0f с после %d страниц", pause, self.pages_fetched)
            self.sleep(pause)

    def _snapshot(self, rule, status):
        if isinstance(rule, str):
            rule = PageReady(selector=rule)
        args = None
        if rule and self.bcfg.content_timeout_s > 0:
            args = dict(selector=rule.selector, markers=list(rule.script_markers),
                        heading=rule.require_heading, expectedId=rule.expected_id,
                        terminal=rule.terminal_selector, interim401=rule.interim_401_selector, initialStatus=status)
        try:
            ready = self.page.evaluate(_TRY_SNAPSHOT, args)
        except PlaywrightError as exc:
            # A navigation can invalidate the JavaScript context between loading and reading the page.
            if "execution context was destroyed" not in str(exc).lower():
                raise
            self.page.wait_for_load_state("domcontentloaded")
            ready = None
        if ready is not None:
            return ready
        if args:
            timeout = self.bcfg.content_timeout_s
            if self.deadline is not None:
                timeout = min(timeout, self.deadline - time.monotonic())
                if timeout <= 0:
                    raise DeadlineReached()
            if status == 401 and rule.interim_401_selector:
                # Wait for the site to finish navigating within the original time budget.
                log.info("HTTP 401 — сайт проверяет браузер. Жду перехода в этой вкладке до %.1f с.", timeout)
            try:
                # Background tabs can suspend animation frames, so poll the DOM on a timer.
                handle = self.page.wait_for_function(_READY, arg=args, timeout=timeout * 1000, polling=100)
                handle.dispose()
            except PlaywrightTimeout:
                # Keep the last document available to parsers with fallback selectors.
                log.debug("За %.1f с ожидаемая разметка не появилась", timeout)
        return self.page.evaluate(_SNAPSHOT)

    def fetch(self, url: str, wait_selector: str | PageReady | None = None) -> FetchResult:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CollectionInterrupted("Совместный сбор остановлен")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise DeadlineReached()
        self._pace()
        self._ensure_page()
        t0 = time.monotonic()
        fetched_at = now_msk()
        try:
            resp = self.page.goto(url, wait_until="domcontentloaded")
            loaded = time.monotonic()
            document = self._snapshot(wait_selector, resp.status if resp else None)
            self.html_times["received"] += 1
            self.html_times["navigation_s"] += loaded - t0
            self.html_times["content_s"] += time.monotonic() - loaded
            status = document.get("status") or (resp.status if resp else None)
            if resp and status != resp.status:
                log.info("%s — первый ответ HTTP %s, открытый документ HTTP %s",
                         urlsplit(url).hostname, resp.status, status)
        except (PlaywrightTimeout, PlaywrightError) as e:
            if self.connect and self._browser is not None and not self._browser.is_connected():
                raise BrowserClosed("Окно Chrome сборщика закрыто — сбор остановлен. Запустите его снова.") from e
            raise FetchError(f"{type(e).__name__}: {str(e).splitlines()[0][:300]}") from e
        finally:
            self._last_end = time.monotonic()
            self.pages_fetched += 1
        return FetchResult(url=url, final_url=document["url"], status=status,
                           html=document["html"], title=document["title"],
                           fetched_at=fetched_at, elapsed_s=time.monotonic() - t0)

    def current_html(self) -> tuple[str, str]:
        self._ensure_page()
        return self.page.content(), self.page.title()

    def bring_to_front(self):
        try:
            self.page.bring_to_front()
        except PlaywrightError:
            pass

    @property
    def interactive(self) -> bool:
        """Whether the operator can interact with the browser."""
        return self.connect or not self.bcfg.headless

    def screenshot(self, path: Path):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(path), full_page=False)
        except PlaywrightError:
            pass
