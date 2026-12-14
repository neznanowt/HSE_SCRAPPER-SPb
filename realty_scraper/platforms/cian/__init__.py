from ..browser_pilot import run_browser_pilot
from . import parse

PLATFORM = parse.PLATFORM


def run_pilot(cfg, n, photos=True, *, grouped=False):
    return run_browser_pilot(cfg, n, photos, parse, grouped=grouped)
