"""The public mirror is HEAD minus a short, named list -- see scripts/export_public.py."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("export_public", ROOT / "scripts" / "export_public.py")
export_public = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_public)


def test_internal_files_are_left_out():
    for path in ("CLAUDE.md", "TODO.txt", "docs/specs/2026-04-01-worker-consumer-plan.md", "sync_to_r2.py", ".gitlab-ci.yml"):
        assert export_public.excluded(path), path


def test_the_worker_itself_goes_out():
    for path in ("LICENSE", "NOTICE", "launcher.py", "worker_agent/agent.py", "docs/P2P_GROUPS.md", "docs/specs.md"):
        assert not export_public.excluded(path), path
