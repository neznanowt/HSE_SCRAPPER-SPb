@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "BASE=%CD%\.venv\Scripts\python.exe"
set "VISION=%CD%\.venv-vision\Scripts\python.exe"

if "%~1"=="" goto menu
if /i "%~1"=="sqlite" goto menu
if /i "%~1"=="setup" goto install
if /i "%~1"=="shell" goto original
if /i "%~1"=="--help" goto original
if /i "%~1"=="train.py" goto original
if /i "%~1"=="predict.py" goto original
if /i "%~1"=="dev\tune.py" goto original
if /i "%~1"=="dev/tune.py" goto original
goto database

:menu
echo.
echo ========== ОЦЕНКА СОСТОЯНИЯ ПОМЕЩЕНИЙ ==========
echo  1  Оценить новые квартиры и обновить изменившиеся
echo  2  Пересчитать все квартиры с фотографиями
echo  3  Показать и сохранить статистику оценок
echo.
echo ========== КОМАНДЫ ОБУЧЕНИЯ ==========
echo  4  Обучение модели                       python train.py --data marked_images
echo  5  Оценка квартир                        python predict.py --input new_photo
echo  6  Просмотр вариантов настройки обучения  python dev\tune.py --list
echo.
echo ========== СПРАВКА ==========
echo  7  python train.py --help
echo  8  python predict.py --help
echo  9  python dev\tune.py --help
echo.
echo  0  Выход
echo.
echo Пункты 1–3 используют SQLite парсера. После остановки выберите 1.
echo Пункты 4–9 работают в папке vision_eval. Пункты 6–9 только выводят информацию.
setlocal EnableDelayedExpansion
set "N="
set "TASK="
set /p "N=Номер пункта и Enter: "
if not defined N exit /b 0
if "!N!"=="0" exit /b 0
if "!N!"=="1" set "TASK=new"
if "!N!"=="2" (
    set "CONFIRM="
    set /p "CONFIRM=Сохранённые оценки будут обновлены. Для подтверждения повторите 2 и Enter: "
    if not "!CONFIRM!"=="2" (endlocal & goto menu)
    set "TASK=all"
)
if "!N!"=="3" set "TASK=stats"
if "!N!"=="4" set "TASK=train.py --data marked_images"
if "!N!"=="5" set "TASK=predict.py --input new_photo"
if "!N!"=="6" set "TASK=dev\tune.py --list"
if "!N!"=="7" set "TASK=train.py --help"
if "!N!"=="8" set "TASK=predict.py --help"
if "!N!"=="9" set "TASK=dev\tune.py --help"
if not defined TASK (
    echo Введите число от 0 до 9.
    endlocal
    goto menu
)
rem Only commands from the fixed list above reach the same entry point as direct calls.
endlocal & set "TASK=%TASK%"
:execute
echo.
call "%~f0" %TASK%
if "%errorlevel%"=="4" goto offer
:back
echo.
pause
goto menu

:offer
echo При первой установке нужен интернет. Библиотеки модели займут место в .venv-vision.
setlocal EnableDelayedExpansion
set "OK="
set /p "OK=Введите 1 для установки или нажмите Enter для отмены: "
if not "!OK!"=="1" (endlocal & goto menu)
endlocal
call "%~f0" setup
if errorlevel 1 goto back
goto execute

:original
rem Relative input and output paths in the author's scripts belong to vision_eval.
if not exist "vision_eval\train.py" goto incomplete
if not exist "vision_eval\predict.py" goto incomplete
if not exist "vision_eval\dev\tune.py" goto incomplete
if not exist "%VISION%" goto needlibs
"%VISION%" -B -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in ('torch','torchvision','pandas','numpy','PIL','openpyxl')))" >nul 2>nul || goto needlibs
set "VIRTUAL_ENV=%CD%\.venv-vision"
set "PATH=%VIRTUAL_ENV%\Scripts;%CD%\MAIN;%PATH%"
cd /d "%~dp0..\vision_eval" || goto incomplete
if /i "%~1"=="shell" goto shell
if /i "%~1"=="--help" goto help
"%VISION%" -B %*
exit /b %errorlevel%

:help
"%VISION%" -B train.py --help || exit /b 1
"%VISION%" -B predict.py --help
exit /b %errorlevel%

:shell
echo Рабочая папка — "%CD%"
echo Меню парсера с SQLite — run_vision sqlite
echo Выход — exit
"%ComSpec%" /d /k
exit /b 0

:database
if not exist "realty_scraper\vision.py" goto incomplete
if not exist "config.yaml" if not defined REALTY_CONFIG goto prepare
if exist "%BASE%" goto ready
if exist "%VISION%" goto ready
:prepare
call "%~dp0run_setup.bat" --auto
if errorlevel 1 exit /b 1
:ready
set "PYEXE=%BASE%"
if exist "%VISION%" (
    "%VISION%" -B -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in ('yaml', 'tzdata', 'numpy', 'PIL')))" >nul 2>nul && set "PYEXE=%VISION%"
)
"%PYEXE%" -B -m realty_scraper.vision %*
exit /b %errorlevel%

:needlibs
echo Для установки библиотек из папки проекта выполните MAIN\run_vision.bat setup
exit /b 4

:install
if not exist "requirements-vision.txt" goto incomplete
if exist "%VISION%" goto packages
if exist "%BASE%" (
    "%BASE%" -B -m venv .venv-vision || goto failed
) else (
    py -3 -m venv .venv-vision || python -m venv .venv-vision || goto failed
)
:packages
"%VISION%" -B -m pip install --only-binary=:all: --disable-pip-version-check --no-input -r requirements-vision.txt || goto failed
"%VISION%" -B -c "import torch, torchvision, pandas, openpyxl, yaml, tzdata, numpy, PIL" || goto failed
exit /b 0

:incomplete
echo Проверьте папки vision_eval, MAIN, realty_scraper и файл requirements-vision.txt в корне проекта.
exit /b 1

:failed
echo Не удалось открыть команды модели. Подробности выше.
echo Проверьте установку Python, интернет, длину пути и место на диске.
echo Повторная установка из папки проекта — MAIN\run_vision.bat setup
exit /b 1
