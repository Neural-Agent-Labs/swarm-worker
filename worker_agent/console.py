"""Make this process's console able to print what we print.

## Why this file exists

The dashboard draws box characters and the help text uses en dashes. On a
Windows console with a legacy code page -- cp1251 on a Russian install, cp1252
on a Western one, cp866 in an SSH session -- `print()` raises
`UnicodeEncodeError` on the first frame. That exception is not cosmetic: it
comes out of `run_worker` before the poll loop starts, so the worker registers
with its group, opens its local API, and then **never asks for a job**. From
outside it looks like a machine that is up and idle.

The guard used to live only in `worker_agent/__main__.py`, which covers the
packaged product (it runs `python -m worker_agent`) and nothing else. Anything
that imports `run_worker` -- a test harness, an embedder, the end-to-end proof
in this repo -- got the old behaviour, and that is exactly how the failure was
found again, on a machine whose stdout was cp1251.

Two halves, and both are needed:

* reconfiguring the STREAM decides which bytes we emit;
* setting the console's code page decides how they are read back. Without the
  second, UTF-8 output on a Russian console arrives as mojibake, which reads as
  a broken program rather than a console setting.

Everything here is best-effort and idempotent. A process with no console (a
service, a pipe, a redirect) is a normal case, not an error.
"""

from __future__ import annotations

import os
import sys

_done = False


def make_console_utf8() -> None:
    """Best effort: emit UTF-8, and ask the console to read it as UTF-8."""
    global _done
    if _done:
        return
    _done = True
    if os.name != "nt":
        return
    try:
        os.system("")  # enable VT100 sequence handling in legacy consoles
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:  # noqa: BLE001 - no console (service, pipe) is fine
            pass
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - a console we cannot reconfigure still runs
        pass


def safe_print(text: str = "", *, end: str = "\n", flush: bool = False) -> None:
    """Print, and never raise because the console cannot spell something.

    The fallback is not "print nothing": a worker whose dashboard cannot draw
    is still a worker, and the operator still needs the words. Unencodable
    characters become `?`, which is ugly and readable, and the process carries
    on to the part that matters.
    """
    try:
        print(text, end=end, flush=flush)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding, "replace") + end)
        if flush:
            sys.stdout.flush()
    except Exception:  # noqa: BLE001 - a closed or broken stdout is not fatal
        pass
