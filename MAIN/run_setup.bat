@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || (
    echo Не удалось открыть папку программы. Распакуйте архив целиком на локальный диск.
    pause
    exit /b 1
)
set "PYTHONUTF8=1"
set "PYEXE=.venv\Scripts\python.exe"
echo.
echo === Установка сборщика квартир Санкт-Петербурга ===
if not exist "requirements.txt" goto incomplete
if not exist "realty_scraper\__main__.py" goto incomplete

rem Проверяем настоящий интерпретатор. Команда из WindowsApps иногда только открывает магазин.
if exist "%PYEXE%" goto check
echo [1/3] Создаю отдельное окружение Python в .venv
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=py -3"
if defined PY goto create
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=python"
if not defined PY goto nopython
:create
%PY% -m venv .venv || goto broken
goto packages

:check
echo [1/3] Проверяю существующее окружение
"%PYEXE%" -c "import sys, pip; sys.exit(sys.version_info < (3, 10))" >nul 2>nul || goto broken

:packages
echo [2/3] Устанавливаю библиотеки сборщика. При первой установке нужен интернет.
"%PYEXE%" -m pip install --disable-pip-version-check --no-input -q -r requirements.txt || goto packagesfailed
echo [3/3] Проверяю настройки
"%PYEXE%" -B -m realty_scraper setup --local || goto failed
echo Установка завершена. Для первого полного сбора в меню введите 1 и нажмите Enter.
if /i not "%~1"=="--auto" echo Откройте меню через MAIN\run_scrapper.bat
if /i not "%~1"=="--auto" pause
exit /b 0

:nopython
echo Не удалось запустить Python 3.10 или новее командами py -3 и python.
echo Установите Python для Windows с https://www.python.org/downloads/
echo Если на первом экране есть Add python.exe to PATH, отметьте его перед Install Now.
echo В Python Install Manager такой галочки может не быть. Проверьте в новом окне PowerShell команду py -3 --version.
echo Закройте это окно и заново откройте MAIN\run_scrapper.bat.
goto stop

:incomplete
echo В папке программы не хватает файлов. Распакуйте весь архив, сохранив структуру папок.
echo Откройте MAIN\run_scrapper.bat из распакованной папки.
goto stop

:broken
echo Не удалось подготовить Python. Проверьте права на запись и установку Python.
echo Если перенесли .venv со старого ПК, переименуйте только её и заново откройте MAIN\run_scrapper.bat.
echo Оставьте папку data и файл config.yaml на месте.
goto stop

:packagesfailed
echo Не удалось установить библиотеки Python. Проверьте интернет, свободное место и права на запись.
echo Для повтора откройте MAIN\run_setup.bat.
goto stop

:failed
echo Настройка не завершена. Исправьте причину, указанную выше, и повторите MAIN\run_setup.bat.
:stop
pause
exit /b 1
