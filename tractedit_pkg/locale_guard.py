# -*- coding: utf-8 -*-
"""Thread-safe C LC_NUMERIC guard for locale-sensitive native I/O."""

from __future__ import annotations

from contextlib import contextmanager
import locale
import threading
from typing import Iterator

_LOCK = threading.Lock()
_DEPTH = 0
_SAVED: str | None = None


@contextmanager
def c_numeric_locale() -> Iterator[None]:
    """Force C LC_NUMERIC for the duration of a native I/O block."""
    global _DEPTH, _SAVED
    entered = False
    with _LOCK:
        current = locale.setlocale(locale.LC_NUMERIC, None)
        if current not in ("C", "POSIX"):
            locale.setlocale(locale.LC_NUMERIC, "C")
            if _SAVED is None:
                _SAVED = current
        elif _DEPTH == 0:
            _SAVED = None
        _DEPTH += 1
        entered = True
    try:
        yield
    finally:
        if entered:
            with _LOCK:
                _DEPTH -= 1
                if _DEPTH == 0 and _SAVED is not None:
                    try:
                        locale.setlocale(locale.LC_NUMERIC, _SAVED)
                    except locale.Error:
                        pass
                    _SAVED = None
