"""Resolve relative paths from the configuration file so the working directory can change."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


def get_or_create_salt(project_dir: Path) -> str:
    """Reuse the project salt to keep seller pseudonyms stable across installations."""
    path = Path(project_dir) / "seller_salt.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    salt = secrets.token_hex(16)
    with path.open("x", encoding="utf-8") as f:
        f.write(salt)
    return salt


@dataclass
class BrowserConfig:
    # Launch owns a browser process. Connect owns a tab in a separate Chrome profile.
    mode: str = "launch"
    cdp_url: str = "http://127.0.0.1:9222"
    chrome_path: str | None = None
    connect_profile_dir: str | None = None
    auto_start_chrome: bool = True
    chrome_args: list[str] = field(default_factory=list)
    channel: str | None = "chrome"  # None selects the Chromium build bundled with Playwright.
    headless: bool = False
    user_data_dir: str = "browser_profile"
    proxy: str | None = None
    user_agent: str | None = None
    locale: str = "ru-RU"
    timezone: str = "Europe/Moscow"
    viewport_width: int = 1366
    viewport_height: int = 900
    page_timeout_s: int = 60
    content_timeout_s: float = 8.0  # Starts after DOMContentLoaded.
    block_resources: list[str] = field(default_factory=lambda: ["image", "media", "font"])


@dataclass
class PacingConfig:
    delay_min_s: float = 7.0
    delay_max_s: float = 16.0
    long_pause_every: int = 40
    long_pause_min_s: float = 60.0
    long_pause_max_s: float = 180.0
    block_pause_s: float = 900.0
    max_block_retries: int = 2
    wait_for_operator: bool = False
    operator_wait_max_s: float = 900.0


@dataclass
class AvitoConfig:
    base_url: str = "https://www.avito.ru"
    region_slug: str = "sankt-peterburg"
    search_path: str = "/sankt-peterburg/kvartiry/prodam/vtorichka-ASgBAgICAkSSA8YQ5geMUg"
    sort: int | None = 104  # Avito uses 104 for date order.
    max_pages_per_query: int = 100
    slice_threshold: int = 4800  # Split large result sets into smaller price ranges.
    price_min: int = 0
    price_max: int = 2_000_000_000
    min_slice_width: int = 50_000
    save_raw_items: bool = True
    save_raw_search: bool = False
    refresh_after_days: int = 30
    max_new_items_per_run: int = 1500
    max_refresh_per_run: int = 300
    max_verify_per_run: int = 300
    image_sizes: list[str] = field(default_factory=lambda: ["640x480", "1280x960"])


@dataclass
class PhotoConfig:
    max_side: int = 384
    jpeg_quality: int = 85
    delay_min_s: float = 0.2
    delay_max_s: float = 0.6
    timeout_s: float = 30.0
    max_attempts: int = 3
    max_per_run: int = 60_000


@dataclass
class VisionConfig:
    prob_cutoff: float = 0.25
    room_conf_min: float = 0.0
    batch_size: int = 64


@dataclass
class Config:
    data_dir: str = "data"
    db_name: str = "realty.sqlite"
    # Keep active SQLite files local. Only a completed backup belongs in a sync folder.
    db_file: str | None = None
    db_copy_to: str | None = None
    seller_hash_salt: str = "change-me"
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    pacing: PacingConfig = field(default_factory=PacingConfig)
    avito: AvitoConfig = field(default_factory=AvitoConfig)
    photos: PhotoConfig = field(default_factory=PhotoConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    base_dir: Path = field(default_factory=Path.cwd, repr=False)

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def db_path(self) -> Path:
        if self.db_file:
            p = Path(self.db_file)
            return p if p.is_absolute() else (self.base_dir / p)
        return self.data_path / self.db_name

    @property
    def db_copy_path(self) -> Path | None:
        if not self.db_copy_to:
            return None
        p = Path(self.db_copy_to)
        return p if p.is_absolute() else (self.base_dir / p)

    def path(self, *parts: str) -> Path:
        return self.data_path.joinpath(*parts)


def _merge(obj, data: dict, where: str):
    names = {f.name: f for f in fields(obj)}
    for key, value in (data or {}).items():
        if key not in names or key == "base_dir":
            raise ValueError(f"Неизвестный параметр конфигурации: {where}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"{where}{key} должен быть словарём")
            _merge(current, value, f"{where}{key}.")
        else:
            setattr(obj, key, value)


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load an explicit path, then REALTY_CONFIG, then the local config.yaml if present."""
    path = path or os.environ.get("REALTY_CONFIG")
    if path is None and Path("config.yaml").exists():
        path = "config.yaml"
    cfg = Config()
    if path:
        p = Path(path).resolve()
        with open(p, encoding="utf-8") as f:
            try:
                values = yaml.safe_load(f)
            except yaml.YAMLError as exc:
                # A YAML error can quote a line containing credentials. Report its location only.
                mark = getattr(exc, "problem_mark", None)
                location = f", строка {mark.line + 1}" if mark else ""
                raise ValueError(f"Ошибка YAML в {p}{location}. Проверьте отступы и кавычки.") from None
            if not isinstance(values, dict):
                raise ValueError(f"В {p} ожидаются параметры в формате «data_dir: data»")
            _merge(cfg, values, "")
        cfg.base_dir = p.parent
    return cfg
