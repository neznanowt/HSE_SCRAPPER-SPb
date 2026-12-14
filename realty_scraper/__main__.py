import sys

try:
    from .cli import main
except ImportError:
    sys.exit("Не удалось загрузить компоненты программы. Проверьте, что архив распакован целиком, "
             "и запустите windows\\setup.bat.")

sys.exit(main())
