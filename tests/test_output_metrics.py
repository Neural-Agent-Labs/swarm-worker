"""What the worker tells the hub it produced is what the customer is billed for.

`output_second` in the /complete payload is the metered quantity. On a packaged
worker there is no ffprobe -- the .zip ships no ffmpeg and nothing puts one on
PATH -- so `_mp4_duration`, a few hundred bytes of integer parsing over the
`mvhd` box, is not a fallback. It is the only measurement that happens.

That parser exists twice in this platform: here, and in movie-studio's
`backend/nal/services/nalnet_worker.py`. The other copy found three defects and
fixed them; this copy did not have the fixes, months later. These tests pin all
three, and the arithmetic on the first one is the reason to care:

    0xFFFFFFFF / 1000 = 4 294 967 seconds = 49.7 days

for a file five seconds long.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from worker_agent.output_metrics import _mp4_duration


def _mp4(duration: int, *, timescale: int = 1000, version: int = 0) -> bytes:
    """The smallest file this parser will read: `ftyp`, then `moov`/`mvhd`.

    Real enough to exercise the box walk -- `mvhd` is reached by descending into
    `moov`, not by scanning for the four bytes.
    """
    if version == 1:
        mvhd_body = (
            bytes([1, 0, 0, 0])
            + b"\0" * 16  # creation + modification, 64-bit each
            + struct.pack(">I", timescale)
            + struct.pack(">Q", duration)
        )
    else:
        mvhd_body = (
            bytes([0, 0, 0, 0])
            + b"\0" * 8  # creation + modification, 32-bit each
            + struct.pack(">I", timescale)
            + struct.pack(">I", duration)
        )
    mvhd = struct.pack(">I", 8 + len(mvhd_body)) + b"mvhd" + mvhd_body
    moov = struct.pack(">I", 8 + len(mvhd)) + b"moov" + mvhd
    ftyp = struct.pack(">I", 16) + b"ftyp" + b"isom" + b"\0\0\0\0"
    return ftyp + moov


def _write(tmp_path: Path, data: bytes) -> Path:
    p = tmp_path / "render.mp4"
    p.write_bytes(data)
    return p


def test_an_ordinary_duration_is_measured(tmp_path):
    assert _mp4_duration(_write(tmp_path, _mp4(1041, timescale=1000))) == pytest.approx(1.041)


def test_the_64_bit_header_is_measured_too(tmp_path):
    got = _mp4_duration(_write(tmp_path, _mp4(48000, timescale=48000, version=1)))
    assert got == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("duration", "version"),
    [(0xFFFFFFFF, 0), (0xFFFFFFFFFFFFFFFF, 1)],
    ids=["32-bit", "64-bit"],
)
def test_all_ones_means_unknown_and_is_refused(tmp_path, duration, version):
    """A muxer that streams and never seeks back to rewrite the header leaves
    this. The old guard was `0 < duration < 2**63 - 1`, which lets the 32-bit
    spelling straight through: a five-second render measured as 49.7 days and
    went into `output_second`, where the hub clamps from above and bills its
    ceiling."""
    assert _mp4_duration(_write(tmp_path, _mp4(duration, version=version))) is None


def test_a_truncated_file_is_unmeasurable_not_plausible(tmp_path):
    """`fh.read(4)` on a short file returns two bytes and `int.from_bytes`
    turns them into a smaller number that looks entirely reasonable. A wrong
    duration that looks right is the worst answer available here."""
    whole = _mp4(1041)
    assert _mp4_duration(_write(tmp_path, whole[:-3])) is None


def test_a_duration_no_render_could_have_is_refused(tmp_path):
    """Not all ones, just absurd: 30 days at timescale 1. Metering nothing
    costs this worker one job's revenue; metering this costs a customer real
    money, and only one of those is recoverable."""
    assert _mp4_duration(_write(tmp_path, _mp4(30 * 24 * 3600, timescale=1))) is None


def test_a_zero_timescale_does_not_divide(tmp_path):
    assert _mp4_duration(_write(tmp_path, _mp4(1041, timescale=0))) is None


def test_a_file_with_no_moov_is_not_an_error(tmp_path):
    """A `.part` renamed too early, or a container we do not understand."""
    assert _mp4_duration(_write(tmp_path, b"\0\0\0\x10ftypisom\0\0\0\0")) is None


def test_two_files_measured_at_once_do_not_read_each_other(tmp_path):
    """`_seek_box` used to return the box size through a module-level list.

    `_video_metrics` runs under `asyncio.to_thread`, so two jobs finishing
    together measured concurrently through one shared mutable -- and the value
    it carried is the bound on where `mvhd` is allowed to be.
    """
    import concurrent.futures

    short = _write(tmp_path, _mp4(1041, timescale=1000))
    long_file = tmp_path / "other.mp4"
    long_file.write_bytes(_mp4(96000, timescale=48000))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(_mp4_duration, short if i % 2 else long_file) for i in range(64)
        ]
        got = [f.result() for f in futures]

    for i, value in enumerate(got):
        expected = 1.041 if i % 2 else 2.0
        assert value == pytest.approx(expected), f"call {i} read the other file's bounds"


class TestTheRuntimeDataFilesActuallyShip:
    """`model_manager` reads `engine-model-files.json` at runtime, and neither
    build script copied it.

    The consequence is not a degraded package, it is an inert one: every
    model_type is unenumerable, `check_model_status` answers `unknown` for all
    of them, `_installed_aliases` drops every alias, and the worker advertises
    nothing -- so it is never given a job, however many weights the user
    downloaded. It would look like a worker that is up and idle.

    This repository has shipped exactly this shape of bug before: `dist/
    nal-worker-0.3.2` went out with a `worker_agent` that had no `p2p`
    directory in it, "because nothing here ever asserted otherwise". This is
    the assertion for the data files.
    """

    @staticmethod
    def _scripts() -> dict[str, str]:
        root = Path(__file__).resolve().parents[1] / "scripts"
        return {
            "build-portable.sh": (root / "build-portable.sh").read_text(encoding="utf-8"),
            "build-portable.ps1": (root / "build-portable.ps1").read_text(
                encoding="utf-8", errors="replace"
            ),
        }

    def test_the_snapshot_is_copied_by_both_builds(self):
        for name, text in self._scripts().items():
            assert "engine-model-files.json" in text, f"{name} does not ship the snapshot"

    def test_both_builds_refuse_a_package_without_it(self):
        """Copying is not enough on its own -- a copy that silently no-ops
        leaves the same inert package. Both scripts already fail the build for
        a missing front door; the snapshot belongs in that same list."""
        for name, text in self._scripts().items():
            after_copy = text.split("engine-model-files.json", 2)
            assert len(after_copy) >= 3, (
                f"{name} names the snapshot once -- it is copied but not verified"
            )

    def test_every_root_data_file_the_code_reads_is_accounted_for(self):
        """Catches the next one. Anything at the repo root that runtime code
        opens by name has to be in the package or deliberately not in it."""
        root = Path(__file__).resolve().parents[1]
        scripts = "".join(self._scripts().values())
        runtime = ["model_manager.py", "launcher.py", "launcher_gui.py"]
        referenced: set[str] = set()
        for module in runtime:
            text = (root / module).read_text(encoding="utf-8")
            for candidate in root.glob("*.json"):
                if candidate.name in text:
                    referenced.add(candidate.name)

        # `worker-config.example.json` is a sample for a human to copy, not
        # something the worker opens; it is named in help text only.
        expected_absent = {"worker-config.example.json"}
        for name in sorted(referenced - expected_absent):
            assert name in scripts, (
                f"{name} is read at runtime and no build script mentions it"
            )
