"""Package-scoped logger. Level from the ASC_LOG environment variable."""

import logging
import os
import sys

_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FMT, "%Y-%m-%d %H:%M:%S"))
    root = logging.getLogger("asc")
    root.setLevel(os.environ.get("ASC_LOG", "INFO").upper())
    root.addHandler(handler)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    if not name.startswith("asc"):
        name = f"asc.{name}"
    return logging.getLogger(name)
