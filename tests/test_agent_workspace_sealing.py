"""Which key the agent answers under, and when it refuses to answer at all.

Two decisions, both of which failed open in their first version, and both of
which fail open *silently* — the join flow, the key store and the panel all
keep working perfectly while the encrypted workspace quietly stops being
encrypted. Neither has an error path an operator would ever see.

1. **Which key seals the result.** This used to be looked up from
   `job["workspace"]`, the routing label the hub supplies, which made the hub
   the authority on whether its own copy of the result was readable. Relabel a
   sealed job `"public"` and the worker returned the answer in clear. It is now
   derived from the envelope the request arrived in, which is the one input the
   hub cannot forge without holding the key.

2. **Whether an unsealed job may run.** Nothing used to require a job from an
   encrypted workspace to actually be sealed, so stripping the envelope
   downgraded the workspace to plaintext with no trace.

The relabelling and stripping tests below are the ones worth keeping. They are
the two attacks the design is for, and both were possible.
"""

from __future__ import annotations

import inspect
import uuid

import pytest

from worker_agent import agent, workspace_keys
from worker_agent import content_crypto as cc

WS = uuid.UUID("9a9b3902-c513-4e5b-ace4-dba3c5fc55d6")
OTHER_WS = uuid.UUID("4d1e0f7a-2c8b-4a51-9f3d-6e0b7c2a11d4")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_keys, "WORKER_DIR", tmp_path)
    monkeypatch.setattr(workspace_keys, "STORE", tmp_path / "workspace_keys.json")
    return tmp_path


# ------------------------------------------------------- which key seals back


def test_the_result_is_sealed_with_the_key_that_opened_the_request(store):
    """The property the whole feature rests on, stated once."""
    kid = workspace_keys.remember(WS, "thekey")
    held = workspace_keys.all_keys()
    psk = agent.result_seal_key(kid, held)
    assert psk == held[kid]
    sealed = cc.seal_text("the model said this", psk, cc.AAD_RESULT)
    assert "the model said" not in sealed
    assert cc.open_text(sealed, held, cc.AAD_RESULT) == "the model said this"


def test_relabelling_a_sealed_job_as_public_does_not_unseal_the_answer(store):
    """The attack the old code lost to.

    A hub that wants to read the result does not need the key — it only needs
    the worker to decide *not to use* it. Setting `workspace: "public"` on a
    job whose params are sealed used to do exactly that, and the request half
    stayed encrypted the whole time so nothing looked wrong.

    `result_seal_key` never sees the label, so there is no longer a value the
    hub can set that reaches this decision.
    """
    kid = workspace_keys.remember(WS, "thekey")
    held = workspace_keys.all_keys()
    assert "workspace" not in inspect.signature(agent.result_seal_key).parameters
    assert agent.result_seal_key(kid, held) is not None


def test_an_unsealed_job_is_answered_in_clear(store):
    """The public pool, and every private workspace nobody encrypted. Sealing
    a reply nobody can open would strand a job that ran perfectly well."""
    workspace_keys.remember(WS, "thekey")
    assert agent.result_seal_key(None, workspace_keys.all_keys()) is None


def test_a_key_that_opened_a_job_and_then_vanished_raises(store):
    """Not reachable in the loop — the same dict is used for both halves — but
    the alternative to raising is returning None, which would answer a sealed
    request in clear. The louder failure is the safe one."""
    with pytest.raises(RuntimeError):
        agent.result_seal_key("deadbeefdeadbeef", {})


# --------------------------------------------------- whether it runs at all


def test_stripping_the_envelope_does_not_downgrade_the_workspace(store):
    """The second attack. If an encrypted workspace's job can arrive unsealed
    and simply run, the encryption is advisory: anything between the client and
    the worker removes it by deleting a field."""
    workspace_keys.remember(WS, "thekey")
    assert agent.refuses_unsealed(str(WS), None) is True


def test_a_sealed_job_is_never_refused(store):
    workspace_keys.remember(WS, "thekey")
    assert agent.refuses_unsealed(str(WS), "somekeyid") is False


def test_a_workspace_we_hold_no_key_for_is_not_refused(store):
    """An unencrypted private workspace is a normal configuration. Refusing it
    would break every workspace that has not opted in."""
    workspace_keys.remember(WS, "thekey")
    assert agent.refuses_unsealed(str(OTHER_WS), None) is False


def test_the_system_pools_are_never_refused_and_never_looked_up(store):
    """`workspace` carries a pool name for unencrypted traffic. These must
    short-circuit before the key lookup, not merely happen to miss it."""
    workspace_keys.remember(WS, "thekey")
    for pool in ("free", "public", ""):
        assert workspace_keys.key_for(pool) is None
        assert agent.refuses_unsealed(pool, None) is False


# ------------------------------------------------------------- the loop wiring


def test_the_agent_reads_the_field_the_hub_actually_sends():
    """The hub sends `workspace`; `workspace_id` exists nowhere in the payload.
    Reading the absent name returns `""`, which reads as a system pool, which
    means every downgrade check passes and every result goes back in clear."""
    source = inspect.getsource(agent.run_worker)
    assert 'job.get("workspace")' in source
    assert 'job.get("workspace_id")' not in source


def test_the_loop_seals_from_the_envelope_and_not_from_the_label():
    """A regression guard with teeth: `key_for` answers "do we hold a key for
    this label", which is the right question for the refusal and the wrong one
    for the sealing. It must not reappear on the sealing path."""
    source = inspect.getsource(agent.run_worker)
    assert "result_seal_key(opened_with" in source
    _, _, after = source.partition("complete_body: dict = {}")
    assert "key_for(" not in after


def test_content_that_cannot_be_opened_is_released_not_failed():
    """A worker rotated out of a workspace is not a broken worker. `/fail` is
    the only outcome that lowers reputation, and another member can run this
    job immediately."""
    source = inspect.getsource(agent.run_worker)
    marker = "ContentKeyUnavailable"
    assert marker in source
    after = source.split(marker, 1)[1][:600]
    assert 'endpoint="release"' in after
    assert 'endpoint="fail"' not in after


def test_a_refused_downgrade_is_also_released_not_failed():
    """Same reasoning: the job is fine and a correctly-configured client can
    resubmit it sealed. Failing would punish the worker for declining."""
    source = inspect.getsource(agent.run_worker)
    after = source.split("refuses_unsealed", 1)[1][:800]
    assert 'endpoint="release"' in after
    assert 'endpoint="fail"' not in after
