"""Turn a built portable folder into something you can actually hand someone.

`build-portable.ps1` / `.sh` produce `dist/nal-worker-<version>/` and verify it
boots. That folder is not a distributable: it is ~7 GB of loose files, and the
last line of both scripts merely *printed* a zip command for a human to run.
This module is that missing step, and it is one module rather than two because
the alternative was the same archive/checksum/page logic written twice, in two
languages, drifting apart at whichever one gets fixed first.

Three things, in order:

1. the archive -- `dist/nal-worker-<version>.zip`
2. its checksum -- `dist/nal-worker-<version>.zip.sha256`, in `sha256sum -c`
   format, so a user on any platform can check it with a tool they already have
3. the download page -- `dist/download/index.html`, built from the archive that
   is actually on disk

(3) reads its version, byte count and digest from (1) and (2) instead of taking
them as arguments. A download page whose checksum was typed by hand is worse
than no checksum at all: it fails for everyone the first time the build changes
and nobody edits the page, which teaches people to skip the check.

WHERE the archive gets hosted is not decided here -- see `--url`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import sys
import zipfile
from pathlib import Path

# Big enough to keep the syscall count down on a 7 GB file, small enough not to
# matter on a build machine.
_CHUNK = 1024 * 1024


# ---------------------------------------------------------------------------
# the archive
# ---------------------------------------------------------------------------


def iter_entries(source: Path) -> list[tuple[Path, str]]:
    """Every path that must survive the round-trip, as (on disk, name in zip).

    Directories are listed as well as files, and that is not tidiness. The
    package ships sixteen empty ones -- `Wan2GP/loras/flux`, `.../qwen`, one per
    model family -- which are where a user drops their own LoRA files and which
    the engine enumerates at startup. A files-only walk (the obvious way to
    write this) drops all sixteen without a word, and the failure surfaces much
    later as a model family that has quietly stopped offering LoRAs.

    Every arcname is prefixed with the source folder's own name, so extracting
    gives you `nal-worker-0.4.0/...` rather than 7 GB loose in Downloads.
    """
    root = source.name
    entries: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(source):
        here = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        if not dirnames and not filenames:
            rel = here.relative_to(source)
            arc = root if rel == Path(".") else f"{root}/{rel.as_posix()}"
            entries.append((here, arc + "/"))
        for name in filenames:
            path = here / name
            rel = path.relative_to(source)
            entries.append((path, f"{root}/{rel.as_posix()}"))
    return entries


def build_zip(source: Path, dest: Path, *, compress_level: int = 6) -> Path:
    """Archive `source` into `dest`. Overwrites.

    `allowZip64` is not optional here -- the payload is around 7 GB and both the
    total and the member count exceed what the original format can address.

    `compress_level` is exposed because the default costs real time on a package
    this size and most of the bulk is CUDA and torch DLLs. Level 1 finishes in
    roughly a third of the time for a few percent more bytes; level 6 is kept as
    the default because the thing being optimised is the user's download, not
    our build.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    if tmp.exists():
        tmp.unlink()
    entries = iter_entries(source)
    with zipfile.ZipFile(
        tmp,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        allowZip64=True,
        compresslevel=compress_level,
    ) as zf:
        for path, arcname in entries:
            if arcname.endswith("/"):
                zf.writestr(zipfile.ZipInfo(arcname), b"")
            else:
                zf.write(path, arcname)
    # Rename only once it is complete, so an interrupted build cannot leave
    # something that looks like a finished release next to a valid checksum.
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# the checksum
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksum(archive: Path) -> Path:
    """Write `<archive>.sha256` in the format `sha256sum -c` expects.

    Two spaces between digest and name, and the *bare* file name rather than a
    path, so the check works from whatever directory the user downloaded into.
    """
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    sidecar.write_text(f"{sha256_file(archive)}  {archive.name}\n", encoding="utf-8")
    return sidecar


def read_checksum(sidecar: Path) -> str:
    return sidecar.read_text(encoding="utf-8").split()[0]


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


def human_size(num_bytes: int) -> str:
    gb = num_bytes / (1024**3)
    if gb >= 1:
        return f"{gb:.2f} GB"
    return f"{num_bytes / (1024**2):.0f} MB"


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWARM Worker __VERSION__</title>
<style>
  :root {
    --ink: #16181d;
    --ink-soft: #565d6b;
    --ground: #f7f7f5;
    --card: #ffffff;
    --line: #e2e2dd;
    --accent: #1f6f4a;
    --accent-ink: #ffffff;
    --code-ground: #f0f0ec;
    --warn-ground: #fdf6e6;
    --warn-line: #e6d3a3;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --ink: #e8e8e4;
      --ink-soft: #9aa1ad;
      --ground: #121317;
      --card: #1a1c21;
      --line: #2c2f36;
      --accent: #4bbd85;
      --accent-ink: #0d1a13;
      --code-ground: #23262c;
      --warn-ground: #251f12;
      --warn-line: #4a3d1e;
    }
  }
  :root[data-theme="dark"] {
    --ink: #e8e8e4;
    --ink-soft: #9aa1ad;
    --ground: #121317;
    --card: #1a1c21;
    --line: #2c2f36;
    --accent: #4bbd85;
    --accent-ink: #0d1a13;
    --code-ground: #23262c;
    --warn-ground: #251f12;
    --warn-line: #4a3d1e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--ground);
    color: var(--ink);
    font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 44rem; margin: 0 auto; padding: 3rem 1.25rem 4rem; }
  h1 { font-size: 1.9rem; line-height: 1.2; margin: 0 0 .25rem; text-wrap: balance; }
  .ver { color: var(--ink-soft); font-variant-numeric: tabular-nums; margin: 0 0 2rem; }
  h2 { font-size: 1.05rem; margin: 2.25rem 0 .6rem; }
  p { margin: 0 0 1rem; }
  .card {
    background: var(--card); border: 1px solid var(--line);
    border-radius: 10px; padding: 1.25rem; margin: 0 0 1.5rem;
  }
  .dl {
    display: inline-block; background: var(--accent); color: var(--accent-ink);
    text-decoration: none; font-weight: 600; padding: .7rem 1.3rem;
    border-radius: 7px;
  }
  .dl:focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }
  .meta {
    margin: .9rem 0 0; color: var(--ink-soft); font-size: .9rem;
    font-variant-numeric: tabular-nums;
  }
  code, .hash {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    background: var(--code-ground); border-radius: 4px; padding: .1rem .35rem;
    font-size: .87em;
  }
  .hash { display: block; padding: .6rem .7rem; overflow-x: auto; white-space: nowrap; }
  pre {
    background: var(--code-ground); border-radius: 7px; padding: .8rem .9rem;
    overflow-x: auto; margin: 0 0 1rem;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .87rem;
  }
  ol, ul { margin: 0 0 1rem; padding-left: 1.3rem; }
  li { margin: .3rem 0; }
  .note {
    background: var(--warn-ground); border: 1px solid var(--warn-line);
    border-radius: 8px; padding: .9rem 1rem; margin: 0 0 1.5rem; font-size: .93rem;
  }
  footer {
    margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid var(--line);
    color: var(--ink-soft); font-size: .85rem;
  }
</style>
</head>
<body>
<div class="wrap">

  <h1>SWARM Worker</h1>
  <p class="ver">Version __VERSION__ &middot; Windows &middot; built __DATE__</p>

  <div class="card">
    __DOWNLOAD__
    <p class="meta">__FILENAME__ &middot; __SIZE__</p>
  </div>

  <h2>Verify what you downloaded</h2>
  <p>The archive is large and the checksum is the only way to know it arrived
     intact. Compare this digest:</p>
  <span class="hash">__SHA256__</span>
  <p>On Windows, in the folder you downloaded into:</p>
  <pre>certutil -hashfile __FILENAME__ SHA256</pre>
  <p>On macOS or Linux, with the <code>.sha256</code> file beside the archive:</p>
  <pre>sha256sum -c __FILENAME__.sha256</pre>

  <h2>What you need</h2>
  <ul>
    <li>Windows 10 or 11, 64-bit</li>
    <li>An NVIDIA GPU with a current driver &mdash; 16 GB of VRAM for video, 13 GB for images</li>
    <li>About __UNPACKED__ of free disk space once unpacked, plus room for models</li>
  </ul>
  <p>Nothing else. Python, CUDA and every dependency are inside the archive;
     there is no installer and nothing is written outside the folder.</p>

  <h2>Running it</h2>
  <ol>
    <li>Unpack the archive. It expands to a single <code>__FOLDER__</code> folder.</li>
    <li>Run <code>Launch_SWARM_Worker.bat</code> from inside it.</li>
    <li>The control panel opens at <code>http://127.0.0.1:8765</code>.</li>
  </ol>
  <p>Unpack somewhere you have space and keep it &mdash; models download into
     this folder, and moving it later means fetching them again.</p>

  <div class="note">
    <strong>Windows will warn you.</strong> The archive is unsigned, so
    SmartScreen shows &ldquo;Windows protected your PC&rdquo; the first time you
    run the launcher. Choose <em>More info</em> &rarr; <em>Run anyway</em>. Check
    the checksum above first &mdash; that is what the warning is standing in for.
  </div>

  <footer>
    SWARM Worker __VERSION__ &middot; __DATE__
  </footer>

</div>
</body>
</html>
"""

_NO_URL = """<p style="margin:0"><strong>Download link not set.</strong>
    This page was built without a hosting URL, so it describes the release
    without linking to it. Rebuild with <code>--url</code> once the download is
    hosted.</p>"""

_URL = '<a class="dl" href="__URL__">Download for Windows</a>'


def render_page(
    *,
    version: str,
    filename: str,
    folder: str,
    size_bytes: int,
    unpacked_bytes: int,
    sha256: str,
    url: str | None,
    date: str,
) -> str:
    """The page, with every fact substituted from the archive on disk.

    `url` is optional on purpose. Which channel the release is served from is
    an open decision, and a page that ships a guessed URL is worse than one
    that admits it has none: the guess 404s silently and looks like a broken
    download rather than an unfinished one.
    """
    download = _URL.replace("__URL__", url) if url else _NO_URL
    page = _PAGE
    for token, value in (
        ("__DOWNLOAD__", download),
        ("__VERSION__", version),
        ("__FILENAME__", filename),
        ("__FOLDER__", folder),
        ("__SIZE__", human_size(size_bytes)),
        ("__UNPACKED__", human_size(unpacked_bytes)),
        ("__SHA256__", sha256),
        ("__DATE__", date),
    ):
        page = page.replace(token, value)
    return page


def directory_size(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(dirpath) / name).stat().st_size
            except OSError:
                # A file that vanished between walk and stat is not worth
                # failing a release over; the figure is advisory.
                pass
    return total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Archive a built portable worker, checksum it, and write its download page."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="the built folder, e.g. dist/nal-worker-0.4.0",
    )
    parser.add_argument(
        "--url",
        default=None,
        help=(
            "public URL the archive will be served from. Omit it and the page "
            "is still written, saying the link is not set."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where the archive lands (default: the source's parent)",
    )
    parser.add_argument(
        "--page-dir",
        type=Path,
        default=None,
        help="where index.html lands (default: <out-dir>/download)",
    )
    parser.add_argument("--compress-level", type=int, default=6, choices=range(0, 10))
    parser.add_argument(
        "--skip-archive",
        action="store_true",
        help="reuse an archive already on disk and only rebuild checksum and page",
    )
    args = parser.parse_args(argv)

    source: Path = args.source
    if not source.is_dir():
        print(f"error: {source} is not a directory", file=sys.stderr)
        return 2

    version = source.name.replace("nal-worker-", "") or "0.0.0"
    out_dir: Path = args.out_dir or source.parent
    archive = out_dir / f"{source.name}.zip"

    if args.skip_archive:
        if not archive.is_file():
            print(f"error: --skip-archive but {archive} does not exist", file=sys.stderr)
            return 2
        print(f"reusing {archive}")
    else:
        print(f"archiving {source} -> {archive} (level {args.compress_level}) ...")
        build_zip(source, archive, compress_level=args.compress_level)

    sidecar = write_checksum(archive)
    digest = read_checksum(sidecar)

    page_dir: Path = args.page_dir or (out_dir / "download")
    page_dir.mkdir(parents=True, exist_ok=True)
    page = page_dir / "index.html"
    page.write_text(
        render_page(
            version=version,
            filename=archive.name,
            folder=source.name,
            size_bytes=archive.stat().st_size,
            unpacked_bytes=directory_size(source),
            sha256=digest,
            url=args.url,
            date=_dt.date.today().isoformat(),
        ),
        encoding="utf-8",
    )

    print(f"archive  : {archive} ({human_size(archive.stat().st_size)})")
    print(f"checksum : {sidecar}")
    print(f"page     : {page}")
    if not args.url:
        print("note     : no --url given, the page says the link is not set")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
