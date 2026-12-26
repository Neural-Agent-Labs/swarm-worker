"""The vendored engine was reproducible from exactly one disk.

`Wan2GP/` is gitignored. What sits there is a clone of `deepbeepmeep/Wan2GP`
with our own merge commits on top — and those merges are on no remote: the
clone has never been pushed anywhere. `git branch -r --contains HEAD` comes
back empty. So the tree every worker runs existed in no repository at all, and
the only record of which version it was, was prose in `docs/`.

The sharp end of that was not the version string. It was
`defaults/model_groups.yaml`: 348 lines that are *ours*, the single file the
vendored tree adds to upstream, sitting inside the ignored directory and
tracked only by the un-pushed clone. It would have gone with the checkout, and
nothing in either repository would have noticed.

What makes the tree reproducible is a pair — the upstream commit it was merged
from, and the overlay of everything we add on top:

  * the upstream commit is `git merge-base HEAD origin/main`, **not** `HEAD`.
    `HEAD` is our own merge commit and cannot be fetched by anyone. Reading the
    difference wrong is easy and quiet: `git diff origin/main HEAD` on this
    checkout reports 204 files and 28,772 deletions, because upstream has moved
    34 commits on since the merge. Against the merge's *actual* parent it is
    one added file.
  * the overlay is copied into `engine-overlay/`, where git can see it.

Most of what follows runs without the engine, deliberately — CI has no engine
tree, and a guard that only runs on the maintainer's laptop is not a guard. The
round-trip is exercised against a synthetic clone built in `tmp_path`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PIN_FILE = ROOT / "engine-pin.json"
OVERLAY_DIR = ROOT / "engine-overlay"


def _pin() -> dict:
    return json.loads(PIN_FILE.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------ the committed pin


def test_the_pin_exists_at_all():
    assert PIN_FILE.is_file(), "engine-pin.json is the artifact — run scripts/pin_engine.py --write"


def test_the_pinned_commit_is_a_real_commit_id():
    """A short sha, a branch name or a tag would all read fine and none of them
    identify a tree for certain."""
    commit = _pin()["upstream_commit"]
    assert len(commit) == 40 and all(c in "0123456789abcdef" for c in commit)


def test_the_pin_points_at_upstream_and_not_at_us():
    """Pinning to a fork of ours would put the pin back on our own disks, which
    is the thing being fixed."""
    repo = _pin()["repo"]
    assert "deepbeepmeep/Wan2GP" in repo
    assert "nal.digital" not in repo and "gitlab" not in repo


def test_every_overlay_file_is_tracked_and_matches_its_digest():
    """The whole point: what we add to the engine is in git, and provably the
    same bytes the pin was taken from."""
    overlay = _pin()["overlay"]
    assert overlay, "an empty overlay means nothing of ours is being preserved"

    for rel, digest in overlay.items():
        if digest == "<deleted>":
            continue
        tracked = OVERLAY_DIR / rel
        assert tracked.is_file(), f"{rel} is in the pin but not in engine-overlay/"
        assert _sha256(tracked) == digest, f"{rel} does not match the digest in the pin"


def test_the_overlay_is_actually_visible_to_git():
    """`engine-overlay/` sitting under an ignore rule would reproduce the exact
    failure — a file that looks preserved and is not."""
    _require_git()
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "engine-overlay"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if listed.returncode != 0:
        pytest.skip("not a git checkout")
    tracked = {line.strip() for line in listed.stdout.splitlines() if line.strip()}
    for rel, digest in _pin()["overlay"].items():
        if digest == "<deleted>":
            continue
        assert f"engine-overlay/{rel}" in tracked, f"engine-overlay/{rel} is not tracked by git"


def test_the_pinned_version_has_a_revendor_record():
    """The pin says what; `docs/` says why and what changed. A version with no
    record is a re-vendor nobody wrote down."""
    version = _pin()["version"]
    records = list((ROOT / "docs").glob("REVENDOR_*"))
    assert any(version in record.name for record in records), (
        f"no docs/REVENDOR_* names version {version}"
    )


def test_the_checker_passes_on_the_committed_state():
    """`scripts/pin_engine.py` with no arguments is what CI runs."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pin_engine", ROOT / "scripts" / "pin_engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check_pin() == 0


# ------------------------------------------- the round trip, without an engine


def _require_git() -> None:
    """The CI image is `python:3.11-slim`; the runner clones with a helper
    image, so the job image itself is not guaranteed to carry git. A missing
    git is "cannot check here", not a failure."""
    if shutil.which("git") is None:
        pytest.skip("git is not available in this environment")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, f"git {' '.join(args)}: {result.stderr}"
    return result.stdout.strip()


@pytest.fixture
def fake_engine(tmp_path):
    """A clone shaped like the real one: an upstream commit, a merge of ours on
    top, and one file that exists only on our side."""
    _require_git()
    repo = tmp_path / "Wan2GP"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "remote", "add", "origin", "https://github.com/deepbeepmeep/Wan2GP.git")

    (repo / "wgp.py").write_text('WanGP_version = "9.99"\n', encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "upstream")
    upstream = _git(repo, "rev-parse", "HEAD")
    # Where upstream is, as far as this clone knows.
    _git(repo, "update-ref", "refs/remotes/origin/main", upstream)

    (repo / "defaults").mkdir()
    (repo / "defaults" / "ours.yaml").write_text("ours: true\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "ours on top")
    return repo, upstream


def _module_for(engine: Path, root: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_pin_engine_scratch", ROOT / "scripts" / "pin_engine.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ENGINE_DIR = engine
    module.ROOT = root
    module.OVERLAY_DIR = root / "engine-overlay"
    module.PIN_FILE = root / "engine-pin.json"
    return module


def test_writing_then_checking_round_trips(fake_engine, tmp_path):
    engine, upstream = fake_engine
    out = tmp_path / "repo"
    (out / "docs").mkdir(parents=True)
    module = _module_for(engine, out)

    assert module.write_pin() == 0
    pin = json.loads((out / "engine-pin.json").read_text(encoding="utf-8"))

    assert pin["upstream_commit"] == upstream, "the pin must name the upstream parent"
    assert pin["local_merge_commit"] != upstream, "and record our own head separately"
    assert pin["version"] == "9.99"
    assert list(pin["overlay"]) == ["defaults/ours.yaml"]
    assert (out / "engine-overlay" / "defaults" / "ours.yaml").read_text(encoding="utf-8") == "ours: true\n"
    assert module.check_pin() == 0


def test_an_edited_overlay_file_is_caught(fake_engine, tmp_path):
    """The failure the digests exist for: the tracked copy drifts from the tree."""
    engine, _ = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)
    module.write_pin()

    (out / "engine-overlay" / "defaults" / "ours.yaml").write_text("ours: false\n", encoding="utf-8")
    assert module.check_pin() == 1


def test_a_moved_engine_is_caught(fake_engine, tmp_path):
    """Someone pulls upstream in the vendored clone and the pin now describes a
    tree nobody is running."""
    engine, _ = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)
    module.write_pin()

    (engine / "wgp.py").write_text('WanGP_version = "10.00"\n', encoding="utf-8")
    _git(engine, "commit", "-qam", "engine moved on")
    assert module.check_pin() == 1


def test_a_dirty_engine_refuses_to_be_pinned(fake_engine, tmp_path):
    """An uncommitted edit is in no history, so a pin taken around it would
    describe a tree that exists nowhere — exactly the problem being fixed."""
    engine, _ = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)

    (engine / "wgp.py").write_text('WanGP_version = "9.99"  # local hack\n', encoding="utf-8")
    with pytest.raises(module.PinError, match="uncommitted"):
        module.read_tree()


def test_an_untracked_model_definition_refuses_to_be_pinned(fake_engine, tmp_path):
    """A new `defaults/` file that was never committed is invisible to the pin.

    The overlay is `git diff upstream HEAD`, i.e. committed history, and the
    dirty check runs with `--untracked-files=no` so that the install artefacts
    (`env/`, `thirdparty/`, `SageAttention/`) do not block a pin. Between those
    two, a brand new model definition was silently carried by neither: `--check`
    printed "engine pin OK" and `--write` copied the old overlay, so the
    definition existed on exactly one disk. That is the sentence this module
    opens with, reproduced by the module itself.

    Found by walking into it on 2026-09-06 while adding
    `defaults/ltx2_25_22B_distilled_w4a8.json`.
    """
    engine, _ = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)

    (engine / "defaults" / "brand_new_model.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(module.PinError, match="untracked"):
        module.read_tree()


def test_an_engine_that_install_set_up_matches_the_pin(fake_engine, tmp_path):
    """`launcher.py install` checks out the upstream commit and lays our files
    on top, so there they are untracked -- and still in this repository."""
    engine, upstream = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)
    module.write_pin()

    _git(engine, "checkout", "-q", upstream)
    ours = engine / "defaults" / "ours.yaml"
    ours.parent.mkdir(exist_ok=True)
    ours.write_bytes((out / "engine-overlay" / "defaults" / "ours.yaml").read_bytes())
    assert module.check_pin() == 0

    ours.write_text("ours: edited\n", encoding="utf-8")
    with pytest.raises(module.PinError, match="untracked"):
        module.read_tree()


def test_untracked_install_artefacts_do_not_block_a_pin(fake_engine, tmp_path):
    """The control, and the reason the check above is scoped to `defaults/`.

    Every real vendored tree carries untracked install output. A blanket
    untracked-file check would fire on every machine that has ever run the
    installer, and a guard that always fires gets turned off.
    """
    engine, _ = fake_engine
    out = tmp_path / "repo"
    out.mkdir()
    module = _module_for(engine, out)

    (engine / "env").mkdir()
    (engine / "env" / "python.exe").write_bytes(b"MZ")
    (engine / "run.bat").write_text("@echo off\n", encoding="utf-8")

    tree = module.read_tree()
    assert set(tree["overlay"]) == {"defaults/ours.yaml"}


def test_a_tree_with_no_history_says_so_plainly(tmp_path):
    """A distributable install has no `.git`. That is not a failed check, it is
    a machine that cannot answer, and the message has to say which."""
    engine = tmp_path / "Wan2GP"
    engine.mkdir()
    module = _module_for(engine, tmp_path / "repo")
    with pytest.raises(module.PinError, match="not a git clone"):
        module.read_tree()


# --------------------------------------------------- against the real engine


@pytest.mark.needs_engine_tree
def test_the_vendored_tree_is_the_pinned_tree():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pin_engine_real", ROOT / "scripts" / "pin_engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not (module.ENGINE_DIR / ".git").exists():
        pytest.skip("the vendored engine is not a clone in this checkout")

    tree = module.read_tree()
    pin = _pin()
    assert tree["upstream_commit"] == pin["upstream_commit"]
    assert tree["version"] == pin["version"]
    assert tree["overlay"] == pin["overlay"]


@pytest.mark.needs_engine_tree
def test_the_tracked_overlay_is_byte_identical_to_the_tree():
    engine = ROOT / "Wan2GP"
    if not engine.is_dir():
        pytest.skip("the vendored engine is not present")
    for rel, digest in _pin()["overlay"].items():
        if digest == "<deleted>":
            continue
        assert (engine / rel).read_bytes() == (OVERLAY_DIR / rel).read_bytes(), (
            f"{rel} differs between the engine tree and engine-overlay/"
        )


def test_the_overlay_is_exempt_from_line_ending_translation():
    """A digest-pinned file that git rewrites on checkout is not pinned.

    Git warned about exactly this the moment the overlay was added ("LF will be
    replaced by CRLF the next time Git touches it"). Left alone, a fresh clone
    on Windows gets CRLF, every digest in the pin stops matching, and — worse
    than a failing check — a re-vendor copies the translated file back into the
    engine tree. `.gitattributes` marks the overlay `-text` for that reason.
    """
    _require_git()
    for rel, digest in _pin()["overlay"].items():
        if digest == "<deleted>":
            continue
        result = subprocess.run(
            ["git", "-C", str(ROOT), "check-attr", "text", "--", f"engine-overlay/{rel}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0:
            pytest.skip("not a git checkout")
        assert result.stdout.strip().endswith(": unset"), (
            f"engine-overlay/{rel} is subject to line-ending translation: {result.stdout.strip()}"
        )


def test_the_bytes_git_stores_are_the_bytes_that_were_pinned():
    """Stronger than checking the working copy, which is what a translation
    would have already changed by the time anyone looked."""
    _require_git()
    for rel, digest in _pin()["overlay"].items():
        if digest == "<deleted>":
            continue
        result = subprocess.run(
            ["git", "-C", str(ROOT), "show", f":engine-overlay/{rel}"],
            capture_output=True,
        )
        if result.returncode != 0:
            pytest.skip("not a git checkout, or the overlay is not staged")
        assert hashlib.sha256(result.stdout).hexdigest() == digest, (
            f"the blob git holds for {rel} is not the blob that was pinned"
        )
