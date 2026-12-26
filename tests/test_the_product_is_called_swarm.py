"""What a person reads says SWARM; what machines exchange keeps its old name.

The product was NAL NET, and its worker HIVE SWARM. Both names are gone from
everything shown to an owner. The names on the wire and on disk are not shown
to anybody and stay: `NAL_NET_*` variables, the pool keys `nal-net` and
`nal-net-free`, `worker_type: nal_net`, and the autostart entry, which is found
by name on machines that already have it.

Read from the string literals (docstrings and comments are for us) and from
the text of the page, so a new message with an old name fails here.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OLD_NAME = re.compile(r"NAL NET|\bHIVE\b")

SHOWN = [
    ROOT / "launcher.py", ROOT / "launcher_gui.py", ROOT / "launcher_ui.py",
    *sorted((ROOT / "worker_agent").rglob("*.py")),
    *sorted((ROOT / "worker_gui").rglob("*.py")),
]

# Installed state: `worker_gui.autostart` looks these up on the machine, so a
# worker that has autostart on would lose it if they changed.
INSTALLED = {"NAL HIVE Worker"}


def _shown_strings(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body and isinstance(node.body[0], ast.Expr)
    }
    return [
        (node.lineno, node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def test_no_message_uses_an_old_name():
    left = [
        f"{path.relative_to(ROOT)}:{line}: {text.strip()[:80]}"
        for path in SHOWN if "__pycache__" not in path.parts
        for line, text in _shown_strings(path.read_text(encoding="utf-8"))
        if text not in INSTALLED and OLD_NAME.search(text)
    ]
    assert left == []


def test_the_panel_page_uses_no_old_name():
    page = (ROOT / "worker_gui" / "static" / "index.html").read_text(encoding="utf-8")
    assert "SWARM" in page
    assert OLD_NAME.findall(page) == []


@pytest.mark.parametrize("script", ["scripts/build-portable.ps1", "scripts/build-portable.sh", "nal-worker.bat"])
def test_the_package_uses_no_old_name(script):
    assert OLD_NAME.findall((ROOT / script).read_text(encoding="utf-8")) == []


def test_the_package_and_its_download_page_name_the_same_launcher():
    """The page tells a stranger which file to run; the build is what makes it."""
    page = (ROOT / "scripts" / "package_release.py").read_text(encoding="utf-8")
    named = set(re.findall(r"<code>(Launch_\w+\.bat)</code>", page))
    assert len(named) == 1
    for script in ("scripts/build-portable.ps1", "scripts/build-portable.sh"):
        text = (ROOT / script).read_text(encoding="utf-8")
        written = set(re.findall(r"(?:OutDir\\|OUTDIR/)(Launch_\w+\.bat)", text))
        assert named <= written, f"{script} writes {sorted(written)}"


def test_the_names_machines_rely_on_did_not_change():
    from worker_agent import pool_status
    from worker_agent.config import WorkerConfig
    from worker_gui import autostart

    assert (pool_status.PAID_HUB, pool_status.FREE_POOL) == ("nal-net", "nal-net-free")
    assert WorkerConfig().worker_type == "nal_net"
    assert (autostart.TASK_NAME, autostart._RUN_VALUE) == ("NAL HIVE Worker", "NAL HIVE Worker")
    assert autostart.UNIT_NAME == "nal-worker.service"
