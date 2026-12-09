"""Entry point for the worker's graphical front-end.

Double-clicking `Launch_HIVE_Worker.bat` lands here: this starts a local-only
web server and opens it in the default browser. The console window that hosts
it is incidental — the user works in the browser tab.

Kept separate from `launcher_ui.py` (the arrow-key TUI) rather than replacing
it: headless boxes and CI still need a terminal path, and `launcher.py` remains
the single implementation both front-ends drive.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOST = "127.0.0.1"
PREFERRED_PORT = 8765
# A second worker on the same machine (the stick's, next to an installed HIVE
# worker) must not take the installed one's port, so the host can name another.
PORT_ENV = "NAL_WORKER_PANEL_PORT"
# Where the address actually bound is written, for a tray menu to open: the
# preferred port may be taken, and then the panel is somewhere else.
URL_FILE = ROOT / ".worker" / "panel-url"


def _preferred_port() -> int:
    try:
        return int(os.environ.get(PORT_ENV, "") or PREFERRED_PORT)
    except ValueError:
        return PREFERRED_PORT


def _free_port(preferred: int) -> int:
    """Return the preferred port, or any free one if it is taken.

    A second copy of the launcher, or anything else already on 8765, would
    otherwise crash the server with an unexplained bind error at startup.
    """
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return s.getsockname()[1]
            except OSError:
                continue
    return preferred


def _open_browser(url: str) -> None:
    """Open the UI once the server answers, so the first load is never a 404."""

    def _wait() -> None:
        for _ in range(60):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((HOST, int(url.rsplit(":", 1)[1]))) == 0:
                    break
            time.sleep(0.25)
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 - a headless box still gets the URL below
            pass

    threading.Thread(target=_wait, daemon=True).start()


def _autostart_label() -> str:
    """The panel's own wording for the switch, so this line points at something.

    The card is titled "Start with Windows" on Windows and "Start with this
    computer" on a systemd box, and it is hidden entirely where neither backend
    works -- a container, WSL without systemd, a musl distribution. Printing the
    Windows label on Linux sent people looking for a switch that either says
    something else or is not there at all.

    Returns "" where there is no switch to point at, and the caller drops the
    line. Falls back to the neutral wording rather than raising: this is a
    banner, and a banner is never worth failing a launch over.
    """
    try:
        from worker_gui import autostart

        if not autostart.supported():
            return ""
        return "Start with Windows" if sys.platform == "win32" else "Start with this computer"
    except Exception:  # noqa: BLE001 - see above
        return "Start with my computer"


def main() -> None:
    # `--no-browser` and `--autostart` exist for the logon task (see
    # worker_gui/autostart.py): nobody is at the keyboard when it fires, so
    # opening a browser tab would be noise, and the worker has to start without
    # a click or the task achieves nothing.
    argv = sys.argv[1:]
    open_browser = "--no-browser" not in argv
    autostart = "--autostart" in argv

    try:
        import uvicorn
    except ImportError:
        print("The graphical launcher needs uvicorn, which ships with the worker package.")
        print("Falling back to the console launcher.\n")
        import launcher_ui

        launcher_ui.main()
        return

    port = _free_port(_preferred_port())
    url = f"http://{HOST}:{port}"
    try:
        URL_FILE.parent.mkdir(parents=True, exist_ok=True)
        URL_FILE.write_text(url, encoding="utf-8")
    except OSError:
        pass

    print("=" * 52)
    print("  HIVE SWARM Worker")
    print(f"  Control panel: {url}")
    if open_browser:
        # Only true when a person started this. The logon task keeps running
        # after the window that started it is gone — which is the point.
        label = _autostart_label()
        if label:
            print("  Keep this window open while the worker runs,")
            print(f"  or turn on '{label}' in the panel.")
        else:
            # No autostart backend here, so there is nothing to turn on. Say the
            # true half rather than advertising a switch the panel is hiding.
            print("  Keep this window open while the worker runs.")
    print("=" * 52)

    if open_browser:
        _open_browser(url)

    # First, ahead of the update check and ahead of importing the panel. If the
    # last update produced code that will not start, this is what puts the
    # working version back — so it has to run before anything that might be the
    # thing that crashes. It imports nothing outside the standard library for
    # exactly that reason; see `worker_agent/bootguard.py`.
    try:
        from worker_agent import bootguard

        bootguard.check()
    except Exception:  # noqa: BLE001 - the guard must never be why nothing starts
        pass

    # Before the panel is imported, and therefore before anything reads its
    # files. Both existing call sites live in `launcher.py`, which only runs
    # when somebody clicks "Start earning" -- so a machine that only ever works
    # for its own offline group, which needs no NAL account at all, never
    # checked for an update in its life. Fully fail-open, like the others.
    # A light worker (the stick's) is updated by the package that carries it,
    # after that package is tested; updating itself here would bypass that.
    light = os.environ.get("NAL_WORKER_LIGHT", "").strip() == "1"
    try:
        if light:
            raise RuntimeError("light worker: updates come with its package")
        from worker_agent.self_update import check_and_update

        res = check_and_update()
        if res.get("updated"):
            print(f"  Updated to {res.get('to') or 'a newer version'}.")
            if res.get("panel"):
                # The panel's own files just changed under us. They are read at
                # import time below, so this run serves the new code -- say so
                # rather than leaving the user wondering why the page moved.
                print("  The control panel was updated as well.")
    except Exception:  # noqa: BLE001 - an update check must never block the panel
        pass

    from worker_gui.server import app

    if autostart:
        from worker_gui.server import autostart_worker_if_requested

        # After the bind, so the panel is already answering when the engine
        # starts filling the log.
        threading.Timer(2.0, autostart_worker_if_requested).start()

    # log_level="warning": uvicorn's per-request access log would drown the
    # worker's own output in the 2.5s status polls the page makes.
    uvicorn.run(app, host=HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
