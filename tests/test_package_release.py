"""What has to be true of the thing we hand a stranger.

The build already verifies that the *folder* boots. Everything here is about
the step after that -- the archive, its checksum and the page -- because a
package that survives all thirteen build checks and then unpacks wrong is
indistinguishable, from the user's side, from one that was never built.
"""

from __future__ import annotations

import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# scripts/ is not a package and is not on the path; the build scripts invoke
# this file by path too, so loading it the same way keeps the test honest about
# what is actually being shipped.
_spec = importlib.util.spec_from_file_location(
    "package_release", ROOT / "scripts" / "package_release.py"
)
assert _spec and _spec.loader
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)


@pytest.fixture
def built(tmp_path: Path) -> Path:
    """A miniature of the real package: nested files, and the empty LoRA dirs."""
    pkg = tmp_path / "nal-worker-9.9.9"
    (pkg / "python" / "Lib").mkdir(parents=True)
    (pkg / "worker_agent").mkdir(parents=True)
    (pkg / ".worker").mkdir(parents=True)
    (pkg / "Launch_SWARM_Worker.bat").write_text("echo hi\n", encoding="utf-8")
    (pkg / "python" / "Lib" / "site.py").write_text("# site\n", encoding="utf-8")
    (pkg / "worker_agent" / "__init__.py").write_text('__version__ = "9.9.9"\n', encoding="utf-8")
    (pkg / ".worker" / "version.json").write_text('{"version": "9.9.9"}', encoding="utf-8")
    for family in ("flux", "qwen", "wan_5B"):
        (pkg / "Wan2GP" / "loras" / family).mkdir(parents=True)
    return pkg


# ---------------------------------------------------------------------------
# the archive
# ---------------------------------------------------------------------------


def test_it_unpacks_into_one_folder_and_not_over_your_downloads(built, tmp_path):
    """Seven gigabytes loose in Downloads is not a recoverable mistake for most
    people, and the naive `arcname = relative path` is exactly how you get it."""
    archive = pr.build_zip(built, tmp_path / "out.zip")
    with zipfile.ZipFile(archive) as zf:
        tops = {name.split("/")[0] for name in zf.namelist()}
    assert tops == {"nal-worker-9.9.9"}


def test_the_empty_lora_directories_survive(built, tmp_path):
    """The package ships one empty directory per model family. They are where a
    user drops their own LoRA files, and a files-only walk omits every one of
    them without an error."""
    archive = pr.build_zip(built, tmp_path / "out.zip")
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    for family in ("flux", "qwen", "wan_5B"):
        assert f"nal-worker-9.9.9/Wan2GP/loras/{family}/" in names


def test_an_extracted_copy_is_the_package_again(built, tmp_path):
    """The round-trip, checked as a whole rather than per-feature: unpack it and
    every file and every directory is back, with its contents."""
    archive = pr.build_zip(built, tmp_path / "out.zip")
    dest = tmp_path / "extracted"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    back = dest / "nal-worker-9.9.9"

    original: set[str] = set()
    for path in built.rglob("*"):
        rel = path.relative_to(built).as_posix()
        original.add(rel + "/" if path.is_dir() else rel)
    restored: set[str] = set()
    for path in back.rglob("*"):
        rel = path.relative_to(back).as_posix()
        restored.add(rel + "/" if path.is_dir() else rel)

    assert restored == original
    assert (back / "worker_agent" / "__init__.py").read_text(encoding="utf-8") == (
        '__version__ = "9.9.9"\n'
    )


def test_zip64_is_on_because_the_real_payload_is_seven_gigabytes(built, tmp_path):
    """Not something a test can reach by building one, so it is pinned at the
    call: without `allowZip64` the real build dies at the 4 GB boundary, after
    however long it took to compress the first four."""
    import inspect

    src = inspect.getsource(pr.build_zip)
    assert "allowZip64=True" in src


def test_an_interrupted_archive_is_not_left_looking_finished(built, tmp_path):
    """It is written beside the target and renamed. A half-written 7 GB file
    under the release name, next to a checksum from the previous run, is the
    worst of the failure modes here."""
    dest = tmp_path / "out.zip"
    calls: list[Path] = []
    real_write = zipfile.ZipFile.write

    def explode(self, filename, arcname=None, **kw):
        calls.append(Path(filename))
        if len(calls) == 2:
            raise OSError("disk full")
        return real_write(self, filename, arcname, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "write", explode)
        with pytest.raises(OSError):
            pr.build_zip(built, dest)
    assert not dest.exists()


# ---------------------------------------------------------------------------
# the checksum
# ---------------------------------------------------------------------------


def test_the_sidecar_is_what_sha256sum_expects(built, tmp_path):
    """Two spaces, and a bare file name rather than a path -- so `sha256sum -c`
    works in whichever directory the user downloaded into."""
    archive = pr.build_zip(built, tmp_path / "nal-worker-9.9.9.zip")
    sidecar = pr.write_checksum(archive)
    line = sidecar.read_text(encoding="utf-8")
    digest, _, name = line.rstrip("\n").partition("  ")
    assert name == "nal-worker-9.9.9.zip"
    assert digest == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert len(digest) == 64


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


def _page(**over) -> str:
    args = {
        "version": "9.9.9",
        "filename": "nal-worker-9.9.9.zip",
        "folder": "nal-worker-9.9.9",
        "size_bytes": 4_000_000_000,
        "unpacked_bytes": 7_600_000_000,
        "sha256": "a" * 64,
        "url": "https://example.invalid/nal-worker-9.9.9.zip",
        "date": "2026-08-27",
    }
    args.update(over)
    return pr.render_page(**args)


def test_the_page_carries_the_digest_that_was_measured():
    assert "a" * 64 in _page()


def test_the_page_without_a_channel_says_so_instead_of_guessing_one():
    """Where this is hosted is an open decision. A page that ships a guessed URL
    404s silently and reads as a broken download rather than an unfinished one,
    so no `href` is emitted at all until there is one to emit."""
    html = _page(url=None)
    assert "Download link not set" in html
    assert 'class="dl" href' not in html


def test_the_page_with_a_channel_links_to_it():
    html = _page()
    assert 'href="https://example.invalid/nal-worker-9.9.9.zip"' in html


def test_the_page_tells_you_both_sizes():
    """The download and the unpacked footprint differ by nearly a factor of two
    at this scale, and a user picking a drive needs the second one."""
    html = _page()
    assert "3.73 GB" in html  # 4e9 bytes compressed
    assert "7.08 GB" in html  # 7.6e9 bytes on disk


def test_the_page_names_the_folder_the_archive_actually_makes():
    assert "nal-worker-9.9.9</code> folder" in _page()


def test_the_page_survives_both_themes():
    """It is rendered in whatever theme the reader's machine is set to, and the
    un-stamped `prefers-color-scheme` case is the common one."""
    html = _page()
    assert "prefers-color-scheme: dark" in html
    assert ':root[data-theme="dark"]' in html
    assert "background: var(--ground)" in html


# ---------------------------------------------------------------------------
# the CLI, which is what the build scripts call
# ---------------------------------------------------------------------------


def test_one_command_produces_all_three_outputs(built, tmp_path, capsys):
    rc = pr.main(["--source", str(built), "--compress-level", "1"])
    assert rc == 0
    out = built.parent
    archive = out / "nal-worker-9.9.9.zip"
    assert archive.is_file()
    assert (out / "nal-worker-9.9.9.zip.sha256").is_file()
    page = (out / "download" / "index.html").read_text(encoding="utf-8")
    assert pr.sha256_file(archive) in page
    assert "Download link not set" in page


def test_the_version_comes_off_the_folder_the_build_named(built, tmp_path):
    """One source of truth for the version: the folder `build-portable` created.
    Passing it separately is how a page ends up advertising a version that is
    not the one in the archive."""
    pr.main(["--source", str(built), "--compress-level", "0"])
    page = (built.parent / "download" / "index.html").read_text(encoding="utf-8")
    assert "Version 9.9.9" in page


def test_rebuilding_only_the_page_does_not_re_zip_seven_gigabytes(built, tmp_path):
    """Adding the URL once the channel is decided must not cost another full
    archive pass."""
    pr.main(["--source", str(built), "--compress-level", "0"])
    archive = built.parent / "nal-worker-9.9.9.zip"
    stamp = archive.stat().st_mtime_ns

    rc = pr.main(["--source", str(built), "--skip-archive", "--url", "https://cdn.example/w.zip"])
    assert rc == 0
    assert archive.stat().st_mtime_ns == stamp
    page = (built.parent / "download" / "index.html").read_text(encoding="utf-8")
    assert 'href="https://cdn.example/w.zip"' in page


def test_skipping_an_archive_that_is_not_there_fails_loudly(built, tmp_path, capsys):
    rc = pr.main(["--source", str(built), "--skip-archive"])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


def test_a_source_that_is_not_a_build_is_refused(tmp_path, capsys):
    rc = pr.main(["--source", str(tmp_path / "nope")])
    assert rc == 2
    assert "not a directory" in capsys.readouterr().err
