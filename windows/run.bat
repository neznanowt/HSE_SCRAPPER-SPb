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
if not exist "%PYEXE%" goto setup
"%PYEXE%" -B -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul || goto setup
if not exist "config.yaml" if not defined REALTY_CONFIG goto setup
:ready
if not "%~1"=="" goto direct
setlocal EnableDelayedExpansion

:menu
echo.
echo ========== Квартиры Санкт-Петербурга ==========
echo  1  Начать новый полный сбор на трёх площадках, до 7 часов
echo  2  Продолжить полный сбор на незавершённых площадках, до 7 часов
echo  3  Только список объявлений с трёх площадок, с первой страницы
echo.
echo  4  Авито — разбор новых карточек
echo  5  Авито — скачивание фото и планировок
echo  6  Циан — разбор новых карточек
echo  7  Циан — скачивание фото и планировок
echo  8  Домклик — разбор новых карточек
echo  9  Домклик — скачивание фото и планировок
echo.
echo 10  Сохранить отчёт по базе в файл
echo 11  Посмотреть результаты, пути к файлам и ошибки
echo 12  Обновить код с GitHub
echo  0  Выход
echo ================================================
echo Первый запуск — 1 и Enter. После остановки — 2 и Enter.
echo Авито, Циан и Домклик работают параллельно. Этапы — список, карточки, фото.
echo Пункт 1 заменит отметки продолжения. Данные и файлы останутся.
set "N="
set /p "N=Номер пункта и Enter: "
if not defined N exit /b 0
if "!N!"=="0" exit /b 0

rem Пользователь выбирает только номер. В Python передаём одну готовую команду.
set "TASK="
if "!N!"=="1"  set "TASK=daily-all --fresh --budget-hours 7"
if "!N!"=="2"  set "TASK=daily-all --resume --budget-hours 7"
if "!N!"=="3"  set "TASK=search-all"
if "!N!"=="4"  set "TASK=items --platform avito --mode new"
if "!N!"=="5"  set "TASK=photos --platform avito"
if "!N!"=="6"  set "TASK=items --platform cian --mode new"
if "!N!"=="7"  set "TASK=photos --platform cian"
if "!N!"=="8"  set "TASK=items --platform domclick --mode new"
if "!N!"=="9"  set "TASK=photos --platform domclick"
if "!N!"=="10" set "TASK=report"
if "!N!"=="11" set "TASK=stats"
if "!N!"=="12" goto update
if not defined TASK (
    echo Такого пункта нет. Введите число от 0 до 12.
    goto menu
)
echo.
"%PYEXE%" -B -m realty_scraper !TASK!
set "RC=!errorlevel!"
echo.
if "!RC!"=="1" (
    echo Команда остановлена. Причина указана выше.
    if "!N!"=="1" echo Когда устраните причину, продолжите полный сбор пунктом 2.
    if "!N!"=="2" echo После устранения причины повторите пункт 2.
)
if "!RC!"=="2" (
    if "!N!"=="1" (
        echo Полный сбор завершён частично. Для продолжения выберите 2.
    ) else if "!N!"=="2" (
        echo Остались незавершённые этапы. Для продолжения снова выберите 2.
    ) else (
        echo Этап выполнен частично. Смотрите сводку в пункте 11. После устранения причины повторите пункт !N!.
    )
)
if "!RC!"=="3" (
    echo Доступ ограничен. Дождитесь восстановления доступа к площадке.
    if "!N!"=="1" echo Для продолжения полного сбора выберите 2.
    if "!N!"=="2" echo Для продолжения полного сбора выберите 2.
)
if !RC! GTR 3 echo Проверьте установку Python и откройте windows\setup.bat. Подробности выше.
pause
goto menu

:update
rem Обновление может заменить сам run.bat. Команды выхода читаются одним блоком заранее.
echo Прежде чем обновлять программу, дождитесь завершения сбора.
echo Обновление из GitHub может заменить ваши правки в коде и инструкциях.
echo База, фотографии и config.yaml останутся на месте.
set "CONFIRM="
set /p "CONFIRM=Для обновления введите Y и нажмите Enter. Остальные ответы отменят обновление: "
if /i not "!CONFIRM!"=="Y" goto menu
(
    "%PYEXE%" -B -m realty_scraper update
    set "RC=!errorlevel!"
    if not "!RC!"=="0" echo Обновление не завершено. Проверьте сообщение выше.
    pause
    exit /b !RC!
)

:direct
"%PYEXE%" -B -m realty_scraper %*
exit /b %errorlevel%

:setup
rem Установка не запускает сбор сама. После неё возвращаемся к выбранному режиму.
call windows\setup.bat --auto
if errorlevel 1 exit /b 1
goto ready
