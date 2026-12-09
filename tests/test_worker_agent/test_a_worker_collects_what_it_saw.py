"""The evidence behind a failure, held on a machine nobody can log into.

Three things are worth breaking here, and only one of them is the happy path.

**Redaction**, because the strings we most want are the ones most likely to
carry something we must not send. Every upload this worker does is a presigned
R2 URL whose query string IS the credential, and an `httpx` error names the URL
it failed on. That is not a hypothetical lapse of judgement later; it is the
normal content of the exception this module is pointed at.

**The delete rule**, because a spool that clears on "the call returned" loses
exactly the reports that mattered -- the ones the hub dropped at its cap, which
is when a fleet is failing hard enough for somebody to need them.

**Not making things worse**, because every line here runs on the failure path of
a job that has already failed, on a machine that may be out of disk.
"""

from __future__ import annotations

import json

import pytest

from worker_agent import diagnostics

#: `None` is a real answer here -- it is what `HubTransport.diagnostics` returns
#: for every shape it could not read -- so "no answer configured" needs its own
#: value. Using None for both made the most important case in the file silently
#: test the happy path instead.
_UNSET = object()


class _FakeTransport:
    """Answers like the hub: a count of what it stored."""

    def __init__(self, stored=None, *, raises=False, answer=_UNSET):
        self._stored = stored
        self._raises = raises
        self._answer = answer
        self.sent: list = []

    async def diagnostics(self, worker_id, payload):
        self.sent.append(payload)
        if self._raises:
            raise RuntimeError("hub is down")
        if self._answer is not _UNSET:
            return self._answer
        n = len(payload["reports"]) if self._stored is None else self._stored
        return {"ok": True, "accepted": n, "dropped": 0, "stored": n}


def _spool(tmp_path, **kw):
    return diagnostics.Spool(tmp_path / "diagnostics.jsonl", **kw)


# ── redaction ────────────────────────────────────────────────────────────────


def test_a_presigned_url_loses_its_signature_and_keeps_its_shape():
    """The single most likely secret to appear here. Every upload and download
    this worker does is presigned, and the query string is the credential."""
    raw = (
        "HTTPStatusError: 403 for url "
        "https://r2.example.com/nal/out/job-1.mp4"
        "?X-Amz-Signature=deadbeefcafe&X-Amz-Credential=AKIAsomething"
    )
    out = diagnostics.redact(raw)

    assert "X-Amz-Signature" not in out
    assert "deadbeefcafe" not in out
    # Still says WHERE it failed, which is the diagnostic half.
    assert "r2.example.com/nal/out/job-1.mp4" in out


def test_a_windows_home_directory_does_not_carry_the_owners_name():
    out = diagnostics.redact(r"FileNotFoundError: C:\Users\Anastasia\wan2gp\outputs\x.mp4")
    assert "Anastasia" not in out
    assert "<home>" in out


def test_a_posix_home_directory_goes_the_same_way():
    out = diagnostics.redact("OSError: /home/artem/.cache/huggingface/blob is corrupt")
    assert "artem" not in out
    assert "<home>" in out


@pytest.mark.parametrize(
    "raw",
    [
        "Authorization: Bearer nnk_live_9f2c1a",
        "api_key=nnk_live_9f2c1a",
        "RuntimeError: token nnk_live_9f2c1a rejected",
    ],
)
def test_a_credential_never_survives_whatever_it_is_called(raw):
    assert "nnk_live_9f2c1a" not in diagnostics.redact(raw)


def test_a_jwt_is_not_evidence():
    raw = "401: eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiI4NyJ9.c2lnbmF0dXJlaGVyZQ"
    assert "eyJzdWIiOiI4NyJ9" not in diagnostics.redact(raw)


def test_the_secret_is_stripped_before_the_truncation_not_after():
    """The order is the whole property. Cutting first can leave a URL whose
    query no longer matches the pattern, so half a signature ships -- a
    redactor defeated by the length of its input is not a redactor."""
    padding = "x" * (diagnostics.MAX_MESSAGE_CHARS - 20)
    raw = f"{padding} https://r2.example.com/a?X-Amz-Signature=deadbeefcafe"
    out = diagnostics.redact(raw)

    assert "deadbeefcafe" not in out
    assert len(out) <= diagnostics.MAX_MESSAGE_CHARS


def test_redaction_of_nothing_is_nothing_rather_than_an_empty_string():
    assert diagnostics.redact(None) is None
    assert diagnostics.redact("   ") is None


def test_an_object_whose_str_explodes_is_dropped_not_raised():
    class Hostile:
        def __str__(self):
            raise ValueError("no")

    assert diagnostics.redact(Hostile()) is None


# ── evidence ─────────────────────────────────────────────────────────────────


def test_an_unreadable_card_is_absent_rather_than_idle(monkeypatch):
    """The same rule as telemetry, and sharper here: a `vram_free_mb` of 0
    invented for a machine with no driver reads as "the OOM was real" on a card
    that does not exist."""
    monkeypatch.setattr(
        diagnostics.gpu, "probe_load", lambda: diagnostics.gpu.LoadSample(None, None, None, 0)
    )
    evidence = diagnostics.collect_evidence()

    assert "gpu_utilization_pct" not in evidence
    assert "vram_free_mb" not in evidence
    assert evidence["driver_present"] is False


def test_free_vram_is_derived_from_the_card_not_asked_for(monkeypatch):
    monkeypatch.setattr(
        diagnostics.gpu, "probe_load", lambda: diagnostics.gpu.LoadSample(91, 15000, 16311, 40)
    )
    evidence = diagnostics.collect_evidence()

    assert evidence["vram_free_mb"] == 16311 - 15000
    assert evidence["gpu_utilization_pct"] == 91


def test_a_wedged_probe_costs_the_reading_and_not_the_report(monkeypatch):
    """`docs/HOME_GPU_FIELD_NOTES.md` §3: on a wedged driver the probe enters a
    sleep no timeout escapes -- and a wedged driver is exactly the failure being
    recorded. A diagnostics module that hangs the worker it is diagnosing is
    worse than no diagnostics."""

    def _boom():
        raise RuntimeError("the driver probe never returned")

    monkeypatch.setattr(diagnostics.gpu, "probe_load", _boom)
    evidence = diagnostics.collect_evidence(model="t2v")

    assert evidence["model"] == "t2v"
    assert "driver_present" not in evidence


def test_the_engine_tail_is_redacted_like_everything_else(monkeypatch):
    monkeypatch.setattr(
        diagnostics.gpu, "probe_load", lambda: diagnostics.gpu.LoadSample(None, None, None, 0)
    )
    evidence = diagnostics.collect_evidence(
        engine_stderr_tail=r"Traceback: C:\Users\Anastasia\wan2gp\wgp.py line 44"
    )
    assert "Anastasia" not in evidence["engine_stderr_tail"]


def test_nothing_outside_the_known_key_set_is_ever_returned(monkeypatch):
    monkeypatch.setattr(
        diagnostics.gpu, "probe_load", lambda: diagnostics.gpu.LoadSample(50, 1, 2, 0)
    )
    evidence = diagnostics.collect_evidence(model="t2v", runtime="wangp")
    assert set(evidence) <= diagnostics._EVIDENCE_KEYS


def test_every_key_this_function_can_emit_is_a_declared_one():
    """Read off the function rather than off one call of it.

    The call above only proves the keys THAT call produced. This is the pin that
    survives the day somebody adds `evidence["prompt"] = ...` on a branch no
    test exercises -- which is the only way a prompt could ever get out of here.
    """
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(diagnostics.collect_evidence)))
    emitted = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "evidence"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    }

    assert emitted, "the scan found nothing, so it would pass on anything"
    assert emitted <= diagnostics._EVIDENCE_KEYS, emitted - diagnostics._EVIDENCE_KEYS


def test_a_driver_reporting_more_used_than_it_has_does_not_report_negative_vram(monkeypatch):
    """A driver bug, and a negative free-VRAM reading is not the smaller version
    of it -- it is a number the owner cannot read and the hub stores as fact."""
    monkeypatch.setattr(
        diagnostics.gpu, "probe_load", lambda: diagnostics.gpu.LoadSample(50, 17000, 16311, 0)
    )
    assert diagnostics.collect_evidence()["vram_free_mb"] == 0


# ── the claim ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB", "gpu_oom"),
        ("OSError: [Errno 28] No space left on device", "disk_full"),
        ("RuntimeError: CUDA error: device-side assert triggered", "gpu_error"),
        ("TimeoutError: job timed out after 900s", "timeout"),
    ],
)
def test_the_worker_guesses_only_at_its_own_faults(message, code):
    assert diagnostics.claim_for(message) == code


def test_an_unrecognised_failure_claims_nothing_rather_than_guessing():
    """None, not "unknown": the hub's taxonomy decides, and a wrong guess it
    has to overrule is worse than no guess at all."""
    assert diagnostics.claim_for("ValueError: the sky is the wrong colour") is None
    assert diagnostics.claim_for(None) is None


def test_the_word_boom_is_not_an_out_of_memory():
    """`oom` inside another word matched on the hub's first edition, and
    `gpu_oom` is a WORKER fault -- a loose pattern charges an unrelated failure
    to a real machine's record."""
    assert diagnostics.claim_for("RuntimeError: boom") is None


# ── the spool ────────────────────────────────────────────────────────────────


def test_a_report_written_before_a_restart_is_still_there_after_one(tmp_path):
    """The reason any of this is on disk. A crash loop restarts the process that
    was holding the evidence in memory."""
    _spool(tmp_path).record(message="CUDA out of memory", job_id="j1")

    reborn = _spool(tmp_path)
    assert len(reborn) == 1
    assert reborn.pending()[0]["error_code"] == "gpu_oom"


def test_the_message_is_redacted_on_the_way_to_the_disk_not_on_the_way_out(tmp_path):
    """So a spool file somebody copies off the machine carries nothing either."""
    spool = _spool(tmp_path)
    spool.record(message=r"FileNotFoundError: C:\Users\Anastasia\out.mp4")

    on_disk = spool.path.read_text(encoding="utf-8")
    assert "Anastasia" not in on_disk


def test_a_half_written_last_line_costs_one_record_not_the_file(tmp_path):
    """Why JSONL. The failure this file is most likely to meet is a power cut
    mid-write, and a truncated array costs everything."""
    spool = _spool(tmp_path)
    spool.record(message="first failure")
    spool.record(message="second failure")
    with spool.path.open("a", encoding="utf-8") as fh:
        fh.write('{"at": 1, "message": "cut off her')

    assert len(spool) == 2


def test_an_over_full_spool_keeps_the_newest_and_counts_what_went(tmp_path):
    spool = _spool(tmp_path, max_records=5)
    for i in range(8):
        spool.record(message=f"failure {i}")

    messages = [r["message"] for r in spool.pending(limit=99)]
    assert messages == [f"failure {i}" for i in range(3, 8)]
    assert spool.spilled == 3


def test_a_record_never_carries_a_key_nobody_asked_for(tmp_path):
    """The evidence dictionary is filtered on THIS side too. Trusting the hub to
    drop what we should not have sent is not a redaction policy."""
    spool = _spool(tmp_path)
    spool.record(message="x", evidence={"vram_free_mb": 5, "prompt": "a cat, oil painting"})

    stored = spool.pending()[0]["evidence"]
    assert stored == {"vram_free_mb": 5}


# ── the delete rule ──────────────────────────────────────────────────────────


async def test_only_what_the_hub_stored_is_deleted(tmp_path):
    """The `deliver()` rule. The hub trims at its cap, and the reports it
    trimmed are the ones a failing fleet most needs to send again."""
    spool = _spool(tmp_path)
    for i in range(5):
        spool.record(message=f"failure {i}")

    transport = _FakeTransport(stored=2)
    assert await diagnostics.drain(transport, "w1", spool) == 2

    left = [r["message"] for r in spool.pending(limit=99)]
    assert left == ["failure 2", "failure 3", "failure 4"]


async def test_an_unreachable_hub_deletes_nothing(tmp_path):
    spool = _spool(tmp_path)
    spool.record(message="failure")

    assert await diagnostics.drain(_FakeTransport(raises=True), "w1", spool) == 0
    assert len(spool) == 1


@pytest.mark.parametrize(
    "answer",
    [
        {"ok": True},
        {"ok": True, "stored": "lots"},
        {"ok": True, "stored": None},
        "200 OK",
        None,
    ],
)
async def test_an_answer_we_cannot_read_deletes_nothing(tmp_path, answer):
    """An unreadable answer is not an optimistic success. This is where a hub
    one version behind, or a proxy returning HTML, would otherwise clear a
    spool it never received."""
    spool = _spool(tmp_path)
    spool.record(message="failure")

    assert await diagnostics.drain(_FakeTransport(answer=answer), "w1", spool) == 0
    assert len(spool) == 1


async def test_a_hub_claiming_more_than_we_sent_cannot_clear_what_it_never_saw(tmp_path):
    """The spool holds more than one batch, which is the only arrangement in
    which the clamp does anything.

    With the spool and the batch the same size, an unclamped `confirm` and a
    clamped one leave the same empty file -- so the first version of this test
    passed against code that let a hub (or a proxy inventing a body) delete
    reports it had never been sent.
    """
    spool = _spool(tmp_path)
    for i in range(diagnostics.BATCH_SIZE + 5):
        spool.record(message=f"failure {i}")

    transport = _FakeTransport(stored=999)
    await diagnostics.drain(transport, "w1", spool)

    assert len(transport.sent[0]["reports"]) == diagnostics.BATCH_SIZE
    # The five that were never sent are still here.
    assert len(spool) == 5


async def test_a_transport_with_no_such_endpoint_keeps_its_reports(tmp_path):
    """A LAN peer has no diagnostics table, and a hub one version behind has no
    such route. Neither is a reason to throw the evidence away."""

    class _Peer:
        pass

    spool = _spool(tmp_path)
    spool.record(message="failure")

    assert await diagnostics.drain(_Peer(), "w1", spool) == 0
    assert len(spool) == 1


async def test_an_empty_spool_costs_no_round_trip(tmp_path):
    transport = _FakeTransport()
    assert await diagnostics.drain(transport, "w1", _spool(tmp_path)) == 0
    assert transport.sent == []


async def test_the_batch_is_bounded_even_when_the_spool_is_not(tmp_path):
    spool = _spool(tmp_path)
    for i in range(diagnostics.BATCH_SIZE + 7):
        spool.record(message=f"failure {i}")

    transport = _FakeTransport()
    await diagnostics.drain(transport, "w1", spool)

    assert len(transport.sent[0]["reports"]) == diagnostics.BATCH_SIZE
    assert len(spool) == 7


async def test_what_goes_over_the_wire_is_the_four_fields_and_nothing_else(tmp_path):
    """`at` is local bookkeeping and the hub stamps its own arrival time. A
    field that leaves this machine should be one somebody chose to send."""
    spool = _spool(tmp_path)
    spool.record(message="CUDA out of memory", job_id="j1", evidence={"vram_free_mb": 4})

    transport = _FakeTransport()
    await diagnostics.drain(transport, "w1", spool)

    report = transport.sent[0]["reports"][0]
    assert set(report) == {"job_id", "error_code", "message", "evidence"}


# ── it must not make a bad machine worse ─────────────────────────────────────


def test_an_unwritable_spool_is_a_warning_not_an_exception(tmp_path):
    """The disk that filled is the disk this file is on. Raising here would turn
    "the job failed" into "the worker stopped"."""
    spool = diagnostics.Spool(tmp_path / "nope" / "diagnostics.jsonl")

    def _boom(*_a, **_kw):
        raise OSError(28, "No space left on device")

    spool._write = _boom  # type: ignore[method-assign]
    spool.record(message="the disk is full")  # must not raise


def test_an_unreadable_spool_reads_as_empty_rather_than_raising(tmp_path):
    path = tmp_path / "diagnostics.jsonl"
    path.write_bytes(b"\x00\xff not json at all")

    assert diagnostics.Spool(path).pending() == []


def test_the_file_is_replaced_atomically_and_leaves_no_debris(tmp_path):
    """An interrupted drain must leave either the old spool or the new one. A
    truncate-then-write leaves a worker that crashed mid-drain with nothing --
    and a crash during a drain is exactly when the reports matter."""
    spool = _spool(tmp_path)
    for i in range(3):
        spool.record(message=f"failure {i}")
    spool.confirm(1)

    leftovers = [p.name for p in tmp_path.iterdir() if p.name != "diagnostics.jsonl"]
    assert leftovers == []
    assert [r["message"] for r in spool.pending(limit=99)] == ["failure 1", "failure 2"]


def test_the_spool_file_is_one_json_object_per_line(tmp_path):
    spool = _spool(tmp_path)
    spool.record(message="one")
    spool.record(message="two")

    lines = spool.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert all(isinstance(json.loads(line), dict) for line in lines)


# ── wiring ───────────────────────────────────────────────────────────────────
#
# On `inspect.getsource` of the specific functions, never on the file: the
# docstrings in this feature NAME the things they are about, so a file-level
# grep is green on prose and red on correct code.


def test_the_failure_path_spools_before_it_hands_the_job_back():
    """Captured at the moment of the failure, because in a moment there will be
    nothing left to look at: the process may restart, the card may be re-probed
    into a different state, and the free disk that caused this is about to
    change."""
    import inspect

    from worker_agent.agent import run_worker

    src = inspect.getsource(run_worker)
    body = src.split('"""', 2)[-1]
    spool_at = body.index("spool.record(")
    fail_at = body.index('endpoint="fail"')
    assert spool_at < fail_at


def test_the_claim_rides_along_on_the_failure_itself():
    """One round trip, not two. The hub verifies the claim against its own
    taxonomy, so sending it can only ever help."""
    import inspect

    from worker_agent.agent import run_worker

    body = inspect.getsource(run_worker).split('"""', 2)[-1]
    tail = body[body.index('endpoint="fail"') :]
    assert '"error_code": claim' in tail[:600]


def test_the_drain_runs_from_the_poll_loop_not_from_the_failure():
    """A worker whose crash took the process down has a spooled report and no
    failure path left to run. The next poll of the next start is the only place
    that still exists."""
    import inspect

    from worker_agent.agent import run_worker

    body = inspect.getsource(run_worker).split('"""', 2)[-1]
    assert "diagnostics.drain(" in body
    # Above the branch that hands a job back: the drain must not wait on a
    # machine that has stopped failing.
    assert body.index("diagnostics.drain(") < body.index("spool.record(")


def test_the_transport_returns_the_body_rather_than_a_boolean():
    """The count in that body is what the spool deletes on. A `-> bool` here
    would leave the caller no way to honour the delete rule at all."""
    import inspect

    from worker_agent.transport import HubTransport

    src = inspect.getsource(HubTransport.diagnostics)
    signature = src.split('"""')[0]
    assert "dict[str, Any] | None" in signature


def test_an_unreadable_answer_from_the_transport_is_none_not_a_guess():
    import inspect

    from worker_agent.transport import HubTransport

    body = inspect.getsource(HubTransport.diagnostics).split('"""', 2)[-1]
    assert body.count("return None") == 3
    assert "resp.status_code >= 400" in body
