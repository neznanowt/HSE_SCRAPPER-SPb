"""Install a local Windows collector or configure a shared database snapshot."""

from __future__ import annotations

import io
import os
import shutil
import sqlite3
import string
import subprocess
import tempfile
from datetime import datetime
import urllib.request
import zipfile
from pathlib import Path

import yaml

from .config import BrowserConfig, Config, get_or_create_salt, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT_FOLDER = "Scraper_avito"
REPO_ZIP = "https://github.com/neznanowt/HSE_SCRAPPER-SPb/archive/refs/heads/main.zip"
WINDOWS_FILES = {"README.md", "СТАРТ.txt", "requirements.txt", "MAIN/run_scrapper.bat", "MAIN/run_setup.bat",
                 "MAIN/run_vision.bat", "requirements-vision.txt"}
VISION_FILES = {"MAIN/run_vision.bat", "requirements-vision.txt", "realty_scraper/vision.py",
                "realty_scraper/vision_model.py", "realty_scraper/vision_report.py"}
# Only the original CLI and its documentation belong in the Windows release.
# Never import weights, marked images or workbooks from a downloaded archive.
ORIGINAL_VISION = {
    "vision_eval/" + name for name in (
        "aggregation.py", "config.py", "data_prep.py", "inference.py", "model_classif.py",
        "predict.py", "train.py", "README.md", "TRAINING_DATA.md", "USAGE.md", "requirements.txt",
        "dev/tune.py", "dev/grids/ordinal_check.py", "dev/docs/combining_rules.md", "dev/docs/TUNING_USAGE.md",
    )
}
VISION_FILES |= ORIGINAL_VISION
# The separate economics script has its own inputs. Never ship workbooks in an update.
ECONOMETRICS_FILES = {"econometrics/econometrics_predictions_real_estate.py",
                      "econometrics/hedonic_regression.png", "econometrics/requirements.txt"}
RELEASE_FILES = WINDOWS_FILES | ORIGINAL_VISION | ECONOMETRICS_FILES
REQUIRED_FILES = WINDOWS_FILES | VISION_FILES | {
    "realty_scraper/__init__.py", "realty_scraper/__main__.py", "realty_scraper/cli.py",
    "realty_scraper/config.py", "realty_scraper/local_setup.py", "realty_scraper/pipeline.py", "realty_scraper/diagnostics.py",
    "realty_scraper/platforms/avito/crawler.py", "realty_scraper/platforms/domclick/parse.py",
    "realty_scraper/platforms/cian/parse.py",
}


def setup_local(config_path: Path | None = None) -> Path:
    """Set up the Windows installation without scanning drives or opening Chrome."""
    from . import db
    from .browser import find_chrome

    custom = config_path or os.environ.get("REALTY_CONFIG")
    path = Path(custom or PROJECT_ROOT / "config.yaml").resolve()
    if path.exists() or (custom and not config_path):
        # A missing explicit configuration must not silently switch the user to a new database.
        cfg = load_config(path)
        print(f"Использую прежние настройки из {path}")
    else:
        defaults = Config(base_dir=path.parent)
        values = {
            "data_dir": defaults.data_dir,
            "seller_hash_salt": get_or_create_salt(defaults.data_path),
            "browser": {"mode": "connect"},
            "pacing": {"wait_for_operator": True},
        }
        # Create the database before the read-only menu actions become available.
        db.connect(defaults.db_path).close()
        with path.open("x", encoding="utf-8") as f:
            yaml.safe_dump(values, f, allow_unicode=True, sort_keys=False)
        cfg = load_config(path)
        print(f"Создал настройки в {path}")
    print(f"Рабочая база — {cfg.db_path}")
    if cfg.browser.mode == "connect" and not (cfg.browser.chrome_path or find_chrome()):
        print("Для сбора установите Google Chrome, затем снова откройте MAIN\\run_scrapper.bat.")
    return path


def find_drive_roots() -> list[Path]:
    """Find mounted Google Drive roots used by the optional setup wizard."""
    roots: list[Path] = []
    names = ("Мой диск", "My Drive")
    if os.name == "nt":
        for letter in string.ascii_uppercase[2:]:
            for name in names:
                p = Path(f"{letter}:\\") / name
                try:
                    if p.is_dir():
                        roots.append(p)
                except OSError:
                    pass
    else:
        home = Path.home()
        cands = [home / "Google Drive" / n for n in names]
        cands += [p / n for p in (home / "Library" / "CloudStorage").glob("GoogleDrive-*") for n in names]
        cands += [p / n for p in Path("/Volumes").glob("GoogleDrive*") for n in names]
        roots = [p for p in cands if p.is_dir()]
    return roots


def local_state_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "AvitoScraper" if base else Path.home() / ".avito-scraper"


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = input(f"{prompt}{suffix}: ").strip().strip('"')
    return answer or default


def run_setup(config_path: Path | None = None, answers: list[str] | None = None) -> Path:
    """Run the optional shared-folder wizard with interactive or scripted answers."""
    feed = iter(answers) if answers is not None else None

    def ask(prompt, default=""):
        if feed is not None:
            return next(feed, "") or default
        return _ask(prompt, default)

    config_path = Path(config_path or PROJECT_ROOT / "config.yaml")
    print("\n=== Настройка сборщика на этом компьютере ===\n")
    if config_path.exists() and ask(f"{config_path.name} уже есть. Перезаписать? (y/n)", "n").lower() not in ("y", "д", "да", "yes"):
        print("Оставляю текущие настройки.")
        return config_path

    roots = find_drive_roots()
    if roots:
        print(f"Нашёл Google Drive: {roots[0]}")
        default_project = str(roots[0] / DEFAULT_PROJECT_FOLDER)
    else:
        print("Google Drive для компьютера не найден. Данные можно хранить локально, а для команды "
              "лучше установить «Google Диск для компьютера» и запустить настройку ещё раз.")
        default_project = str(PROJECT_ROOT / "data_project")
    project = Path(ask("Папка проекта (данные будут в её подпапке data)", default_project))
    project.mkdir(parents=True, exist_ok=True)
    data_dir = project / "data"
    state = local_state_dir()
    local_db = state / "realty.sqlite"
    shared_db = data_dir / "realty.sqlite"
    on_drive = any(str(project).startswith(str(r)) for r in roots)

    cfg = {
        "data_dir": str(data_dir),
        "db_file": str(local_db),
        "db_copy_to": str(shared_db) if on_drive else None,
        "seller_hash_salt": get_or_create_salt(project),
        "browser": {"mode": "connect", "cdp_url": "http://127.0.0.1:9222"},
        "pacing": {"wait_for_operator": True},
    }
    config_path.write_text("# Создано командой `python -m realty_scraper setup`.\n"
                           + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Seed a new local database from an existing shared snapshot only once.
    if shared_db.exists() and not local_db.exists():
        from .db import copy_db
        copy_db(shared_db, local_db)
        n = sqlite3.connect(local_db).execute("SELECT COUNT(*) FROM listings").fetchone()[0]
        print(f"Взял за основу базу с Drive: {n} объявлений.")

    print(f"\nГотово. Настройки: {config_path}")
    print(f"  данные (фото, отчёты, журналы): {data_dir}")
    print(f"  база: {local_db}" + (f"\n  копия базы для команды: {shared_db}" if on_drive else ""))
    print("Для первого полного сбора откройте MAIN\\run_scrapper.bat и выберите 1.\n")
    return config_path


def open_chrome(bcfg: BrowserConfig, url: str = "https://www.avito.ru/sankt-peterburg") -> None:
    from .browser import chrome_is_listening, start_chrome

    if chrome_is_listening(bcfg.cdp_url):
        print("Окно Chrome сборщика уже открыто (порт отладки отвечает).")
        return
    start_chrome(bcfg, url)
    print("Открыл окно Chrome сборщика. Это отдельный профиль: ваши вкладки, пароли и почта ему не видны.\n"
          "Можно войти на Авито, если нужно. Окно можно свернуть, но не закрывать во время сбора.")


def _read_release(data: bytes) -> dict[Path, bytes]:
    """Validate a GitHub source archive in memory before changing the installation."""
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        roots = {name.split("/")[0] for name in archive.namelist() if name}
        if len(roots) != 1 or roots & {"", ".", ".."}:
            raise RuntimeError("В архиве обновления отсутствует единая папка проекта.")
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = member.filename.split("/")[1:]
            if not parts or any(p in {"", ".", ".."} or "\\" in p or ":" in p for p in parts):
                raise RuntimeError("Некорректный путь в архиве обновления.")
            name = "/".join(parts)
            # Repository-only tools and examples do not belong in a portable installation.
            module = (parts[0] == "realty_scraper" and name.endswith(".py")
                      and all(p.isidentifier() for p in parts[1:-1]) and parts[-1][:-3].isidentifier()
                      and name != "realty_scraper/notebook.py")
            if name not in RELEASE_FILES and not module:
                continue
            rel = Path(*parts)
            if rel in files or member.file_size > 4 * 1024 * 1024:
                raise RuntimeError(f"Недопустимый файл в архиве обновления — {rel}")
            content = archive.read(member)
            if rel.suffix == ".py":
                # Reject syntax incompatible with this installation without running downloaded code.
                compile(content, str(rel), "exec")
            if rel.suffix == ".bat":
                content = content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            files[rel] = content
    # An older archive would overwrite shared settings and leave run_vision.bat unusable.
    missing = REQUIRED_FILES - {p.as_posix() for p in files}
    if VISION_FILES & missing:
        raise RuntimeError("В архиве обновления нет полной версии модуля оценки. "
                           "Локальные файлы сохранены. Дождитесь публикации версии с папками MAIN и vision_eval.")
    if missing:
        raise RuntimeError("Архив неполный. Не хватает файлов — " + ", ".join(sorted(missing)))
    return files


def _replace_file(dest: Path, content: bytes) -> None:
    """Write a complete sibling file before making it visible at the destination."""
    # On Windows a private temporary directory can give its restrictive ACL to moved files.
    # A sibling inherits the installation folder's permissions and stays on the same volume.
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".code-update-", delete=False)
    pending = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        os.replace(pending, dest)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def _install_release(root: Path, files: dict[Path, bytes]) -> str:
    """Replace files individually and restore prior contents on write errors."""
    root = root.resolve()
    changed = {}
    previous = {}
    for rel, content in files.items():
        dest = root / rel
        if dest.resolve() != dest or dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise RuntimeError(f"Не удалось проверить путь обновления — {rel}")
        before = dest.read_bytes() if dest.exists() else None
        if before != content:
            changed[rel] = content
            if before is not None:
                previous[rel] = before
    if not changed:
        return "Установлена актуальная версия. Файлы совпадают с GitHub."

    folder = root / ".code-backups"
    if folder.resolve() != folder:
        raise RuntimeError("Папка резервных копий не должна быть ссылкой.")
    folder.mkdir(exist_ok=True)
    backup = folder / f"code_{datetime.now():%Y%m%d_%H%M%S_%f}.zip"
    with zipfile.ZipFile(backup, "x", compression=zipfile.ZIP_DEFLATED) as old:
        for rel, content in previous.items():
            old.writestr(rel.as_posix(), content)

    applied = []
    try:
        # Switch the menu last. cmd.exe has already read its entire update block.
        for rel in sorted(changed, key=lambda p: p.as_posix() == "MAIN/run_scrapper.bat"):
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            _replace_file(dest, changed[rel])
            applied.append(rel)
    except OSError as exc:
        failed = []
        for rel in reversed(applied):
            try:
                if rel in previous:
                    _replace_file(root / rel, previous[rel])
                else:
                    (root / rel).unlink(missing_ok=True)
            except OSError:
                failed.append(str(rel))
        if failed:
            raise RuntimeError(f"Не удалось восстановить {', '.join(failed)}. Копия кода — {backup}") from exc
        raise RuntimeError("Обновление отменено. Прежний код сохранён. Закройте редакторы файлов "
                           "и проверьте права на запись.") from exc

    follow_up = ("Откройте MAIN\\run_setup.bat для установки новых зависимостей."
                 if Path("requirements.txt") in changed else "Заново откройте MAIN\\run_scrapper.bat.")
    return f"Код обновлён из GitHub. Изменено файлов — {len(changed)}. Прежний код в {backup}.\n{follow_up}"


def run_update(root: Path = PROJECT_ROOT, zip_url: str = REPO_ZIP) -> str:
    """Fast-forward a Git checkout or install the Windows files from the main branch."""
    if (root / ".git").exists():
        if not shutil.which("git"):
            raise RuntimeError("Для обновления этой копии репозитория установите Git.")
        out = subprocess.run(["git", "-C", str(root), "pull", "--ff-only"], capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        if out.returncode:
            raise RuntimeError("Git не смог обновить ветку. Проверьте подключение и локальные изменения.\n"
                               + (out.stderr or out.stdout).strip())
        return "Git завершил обновление. Заново откройте MAIN\\run_scrapper.bat."

    try:
        with urllib.request.urlopen(zip_url, timeout=60) as response:
            files = _read_release(response.read())
    except (zipfile.BadZipFile, SyntaxError) as exc:
        raise RuntimeError("Архив повреждён или несовместим с этой версией Python. Файлы оставлены на месте.") from exc
    except OSError as exc:
        raise RuntimeError("Не удалось скачать архив с GitHub. Проверьте интернет и повторите позже.") from exc
    return _install_release(root, files)
