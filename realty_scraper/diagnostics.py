"""Translate technical errors into concise guidance while preserving stored error codes."""

import errno
import re
import sqlite3

from .models import BrowserUnavailable, CollectionInterrupted, ParseError


SITES = {"all": "Все площадки", "avito": "Авито", "cian": "Циан", "domclick": "Домклик"}
MODES = {"daily": "полный сбор", "search": "список объявлений", "items_new": "новые карточки",
         "items_refresh": "обновление карточек", "items_verify": "проверка объявлений",
         "photos": "файлы", "reparse": "разбор сохранённых страниц", "pilot": "пробный сбор",
         "probe": "проверка сайта", "vision_new": "оценка новых и изменённых квартир",
         "vision_all": "повторная оценка квартир"}
STAGES = {"search": "список объявлений", "item": "карточка", "items": "карточки",
          "photo": "файлы", "photos": "файлы", "reparse": "сохранённая страница",
          "vision": "оценка помещений"}
STATUSES = {"ok": "готово", "partial": "выполнено частично", "blocked": "доступ ограничен",
            "running": "завершение пока не записано", "interrupted": "прервано", "error": "ошибка"}

# Older runs use both ParseError and parse_error. Never echo arbitrary page content in summaries.
_REASONS = {
    "blocked": "Сайт ограничил доступ или запросил проверку. Проверьте доступ в Chrome сборщика.",
    "fetcherror": "Не удалось загрузить страницу. Проверьте интернет и доступность сайта.",
    "parseerror": "Страница открылась, но данные не удалось распознать. При повторении проверьте журнал.",
    "unexpectedpage": "Вместо ожидаемой страницы открылся другой документ. Проверьте сайт в Chrome.",
    "idmismatch": "Открылось другое объявление. Данные по исходному ID оставлены без изменений.",
    "visionphoto": "Снимок недоступен или повреждён. Восстановите файл и выберите 1 в run_vision.bat.",
    "visionfailed": "Оценка прервана. Подробности в журнале vision.",
    "visionexport": "Не удалось записать Excel. Закройте книгу и повторите пункт 1 в run_vision.bat.",
    "photofailed": "Файл не скачан, попытки исчерпаны. Проверьте доступ к файлу и место на диске.",
    "nocards": "В списке не найдены ссылки на объявления. Проверьте выдачу на сайте.",
    "paginationloop": "Сайт повторил страницу. Следующий обход этой выдачи начнётся сначала.",
    "priceoutofrange": "Встречена цена за границами запроса. Проверьте ценовой диапазон.",
    "slicecountmismatch": "Количество объявлений по ценовым диапазонам не совпало с итогом сайта.",
    "sliceidmismatch": "В ценовых диапазонах не нашлись все объявления из общего списка.",
    "sliceincomplete": "Не удалось подтвердить полный обход ценового диапазона. Проверьте журнал.",
}


def issue(kind, message=""):
    key = (kind or "").replace("_", "").lower()
    text = str(message or "")
    http = re.search(r"\b(?:HTTP\s+|status=)([1-5]\d\d)\b", text, re.I)
    code = http[1] if http else ""
    if code == "429":
        return "HTTP 429. Сайт временно ограничил частоту запросов. Сделайте перерыв."
    if code == "401" and "проверки браузера" in text:
        return "HTTP 401. Проверка браузера не завершилась. Проверьте доступ в Chrome сборщика."
    if code in ("401", "403", "439") and key == "blocked":
        return f"HTTP {code}. Сайт не предоставил доступ. Проверьте, открывается ли он в Chrome сборщика."
    if key == "fetcherror":
        if code.startswith("5"):
            return f"HTTP {code}. Ошибка на стороне сайта. Повторите позже."
        if "timeout" in text.lower() or "timed out" in text.lower():
            return "Страница не загрузилась за отведённое время. Проверьте соединение и повторите позже."
    if key == "photofailed" and ("Errno 28" in text or "WinError 112" in text):
        return "Запись файла не удалась. Освободите место на диске. Попытки исчерпаны."
    prefix = f"HTTP {code}. " if code and code != "200" else ""
    return prefix + _REASONS.get(key, "Подробности есть в журнале запуска.")


def explain(exc):
    """Suggest a recovery step for known failures without printing a traceback."""
    if isinstance(exc, (BrowserUnavailable, CollectionInterrupted, RuntimeError)):
        return str(exc)
    if isinstance(exc, sqlite3.Error):
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            return "База занята. Завершите редактирование в других программах и дождитесь окончания другого сбора."
        if "disk is full" in msg:
            return "Базу не удалось записать. Освободите место на диске с данными."
        if "malformed" in msg or "not a database" in msg:
            return "SQLite не может прочитать базу. Сохраните папку данных и проверьте путь и резервную копию."
        if "readonly" in msg or "unable to open" in msg:
            return "Нет доступа к базе. Проверьте путь в config.yaml и права на папку данных."
        return "Ошибка SQLite. Проверьте путь к базе и совместимость её версии со сборщиком."
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
            return "Не хватает места на диске. Освободите место в разделе, где хранятся данные."
        if isinstance(exc, PermissionError):
            return "Не удалось открыть файл или папку. Проверьте права на запись и закройте редактор файла."
        if isinstance(exc, FileNotFoundError):
            return f"Файл не найден — {exc.filename or 'проверьте путь в настройках'}."
    if isinstance(exc, ImportError):
        return "Не удалось загрузить библиотеку Python. Запустите MAIN\\run_setup.bat."
    if isinstance(exc, ParseError):
        return issue("parse_error")
    return f"Непредвиденная ошибка ({type(exc).__name__}). Проверьте журнал запуска."


def outcome(stats):
    """Explain an incomplete run using counters from the stages that actually ran."""
    if stats.get("export_failed"):
        return issue("vision_export")
    if stats.get("model_hash") and stats.get("failed"):
        return issue("vision_photo")
    stages = [v for v in stats.values() if isinstance(v, dict)]
    if stats.get("stopped_by_deadline") or any(
        s.get("stopped_by_deadline") or s.get("stopped") == "DeadlineReached" for s in stages
    ):
        return "Истекло время запуска."
    if any(s.get("more_pending") for s in stages):
        return "Достигнут лимит карточек за запуск. В очереди ещё есть объявления."
    if any(s.get("failed") or s.get("parse_error") for s in stages):
        return "Есть ошибки обработки. Проверьте пункт 13 и журнал запуска."
    search = stats.get("search")
    if isinstance(search, dict) and (search.get("reached_last_page") is False or search.get("complete") is False):
        return "Обход списка не завершён."
    return ""
