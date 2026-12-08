"""Consistent console logging for every script.

One place for the format, because the scripts are launched by double-clicking
start.bat as often as from a terminal, and a wall of tracebacks helps nobody.
"""

from __future__ import annotations

import logging

_FORMAT = "%(levelname)-7s %(message)s"


def setup_logging(verbose: bool = False) -> None:
    """Configure root logging once, at INFO (or DEBUG with ``--verbose``)."""
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
    root.addHandler(handler)
    root.setLevel(level)
    # These libraries log a version banner and a settings dump on every import.
    for noisy in ("ultralytics", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
