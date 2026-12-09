"""The memory profile, and the panel control that pins it.

`launcher.engine_profile()` has always chosen an mmgp profile from measured RAM
and VRAM, and an operator has always been able to override it by exporting
`NAL_WAN2GP_PROFILE`. Nobody who installs the packaged worker exports anything,
so on every consumer machine the choice was whatever two numbers implied --
even when the owner could see it was wrong, because the card was already busy
or the machine swaps.

Most of what these tests pin is *precedence*, because that is where a control
like this goes quietly wrong. Three things can decide the profile, and if the
order is not exactly environment > saved pin > measurement then either the
panel shows a number the engine does not use, or a click silently overrules a
deployment's own configuration. Both look like the feature works.

The other half is the ladder's thresholds, which were written on the capacities
hardware is sold with rather than the ones it reports.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import launcher
from worker_gui import server
from worker_gui.server import ProfileBody


@pytest.fixture(autouse=True)
def _fixed_machine(monkeypatch):
    """A 64 GB / 8 GB machine, so `auto` is a stable 2 in every test below."""
    monkeypatch.delenv("NAL_WAN2GP_PROFILE", raising=False)
    monkeypatch.setattr(server, "_MEM_CACHE", None)
    monkeypatch.setattr(launcher, "measure_memory", lambda: (64.0, 8.0))
    yield
    monkeypatch.setattr(server, "_MEM_CACHE", None)


def _saved(value):
    """Pin `value` as the saved profile, for both launcher and panel."""
    return patch.object(launcher, "saved_profile", MagicMock(return_value=value))


# ------------------------------------------------------------------- the ladder


@pytest.mark.parametrize(
    ("ram", "vram", "expected"),
    [
        (8.0, 8.0, 5),
        (64.0, 32.0, 1),
        (64.0, 8.0, 2),
        (32.0, 32.0, 3),
        (32.0, 8.0, 4),
    ],
)
def test_the_ladder_maps_a_machine_to_a_profile(ram, vram, expected):
    assert launcher.auto_profile(ram, vram) == expected


@pytest.mark.parametrize(
    ("ram", "vram", "expected", "why"),
    [
        (31.8, 23.99, 3, "a real 24 GB card reports 24564 MiB = 23.99 GB"),
        (47.8, 7.9, 2, "a real 48 GB machine reports about 47.8 GB"),
        (15.9, 7.9, 4, "a real 16 GB machine must not land on the slowest profile"),
        (13.7, 15.9, 5, "the machine in engine_profile's docstring still needs 5"),
    ],
)
def test_the_thresholds_are_written_on_reported_capacity_not_sold_capacity(
    ram, vram, expected, why
):
    """Hardware never reports the round number it is sold as.

    Thresholds of exactly 24 and 48 excluded the very cards and machines they
    were written for: `vram >= 24` is false for every real 24 GB card, and
    `ram < 16` was true for every real 16 GB machine, putting it on profile 5.
    """
    assert launcher.auto_profile(ram, vram) == expected, why


def test_an_unmeasurable_machine_is_not_treated_as_a_tiny_one():
    """0.0 means "could not read it", not "has none of it".

    Falling to profile 5 there would put every machine we cannot measure on the
    slowest setting -- not a safe default but a permanent, invisible
    performance cut.
    """
    assert launcher.auto_profile(0.0, 0.0) == 4


# --------------------------------------------------------- what wins, and when


def test_with_nothing_pinned_the_measurement_decides():
    assert launcher.resolve_profile("", 64.0, 8.0) == ("2", "auto")


def test_a_saved_pin_beats_the_measurement():
    assert launcher.resolve_profile("5", 64.0, 8.0) == ("5", "panel")


def test_an_exported_variable_beats_a_saved_pin(monkeypatch):
    """The deployment keeps the last word over a click.

    `Dockerfile.worker` and any orchestrated rollout configure the worker by
    environment. If a saved pin could override that, a machine would drift away
    from the configuration it was deployed with and nothing would say so.
    """
    monkeypatch.setenv("NAL_WAN2GP_PROFILE", "1")
    assert launcher.resolve_profile("5", 64.0, 8.0) == ("1", "environment")


@pytest.mark.parametrize("junk", ["auto", "6", "0", "3.5", "; rm -rf /", "  "])
def test_a_value_mmgp_does_not_know_falls_through_to_the_measurement(junk):
    """It must not be passed on.

    `app/config.py` types this variable as `int` under pydantic-settings, so an
    unknown value raises at import: the engine would not start at all, through
    all five restart backoffs, over a typo in a JSON file that
    `worker-config.example.json` invites people to hand-edit.
    """
    assert launcher.resolve_profile(junk, 64.0, 8.0) == ("2", "auto")


# ------------------------------------- the decision holds for every start path


def test_every_start_path_honours_the_pin():
    """The point of resolving inside `engine_profile()`.

    The panel, the console launcher (`launcher_ui.py`) and `python launcher.py
    start-earn` all reach the engine through this one function. An earlier
    draft had the panel inject the pin into the child environment instead,
    which covered the panel alone -- someone who pinned 5 because the engine
    ran out of memory, then started the worker from the console on the next
    reboot, would silently have got the automatic choice back.
    """
    with _saved("5"):
        assert launcher.engine_profile() == "5"
    with _saved(""):
        assert launcher.engine_profile() == "2"


def test_the_chosen_profile_and_its_source_are_logged():
    """`.worker/worker.log` is what support reads afterwards. A setting whose
    effect leaves no trace there cannot be diagnosed at all."""
    with _saved("5"), patch.object(launcher, "log") as logged:
        launcher.engine_profile()
    line = " ".join(str(c.args[0]) for c in logged.call_args_list)
    assert "5" in line
    assert "VerylowRAM_LowVRAM" in line
    assert "pinned in the panel" in line


def test_the_panel_and_the_engine_never_disagree():
    """The one test that catches a second copy of any of this.

    The panel used to measure RAM with its own probe, rounded to one decimal;
    the launcher used a raw float. On a 15.96 GB machine that reads as 16.0 and
    lands on the other side of a threshold, so the card would have promised a
    profile the engine then did not use.
    """
    for pin in ("", "1", "5"):
        with _saved(pin):
            assert server._profile()["effective"] == launcher.engine_profile()


# ------------------------------------------------------------------- the panel


@pytest.mark.asyncio
async def test_the_panel_reports_the_source_it_will_actually_come_from():
    with _saved(""):
        out = await server.profile_get()
    assert (out["effective"], out["source"]) == ("2", "auto")
    assert out["env_locked"] is False

    with _saved("5"):
        out = await server.profile_get()
    assert (out["effective"], out["source"]) == ("5", "panel")


@pytest.mark.asyncio
async def test_an_environment_pin_shows_as_locked(monkeypatch):
    """Otherwise the user edits the control, the POST succeeds, the panel shows
    the new number, and the engine keeps running the old one forever."""
    monkeypatch.setenv("NAL_WAN2GP_PROFILE", "1")
    with _saved("5"):
        out = await server.profile_get()
    assert out["env_locked"] is True
    assert out["source"] == "environment"
    assert out["saved"] == "5", "the pin is kept, it is just not in force"
    assert "environment" in out["source_text"]


@pytest.mark.asyncio
async def test_a_change_while_running_is_reported_as_needing_a_restart():
    """The engine reads the profile once, at import, and bakes it into argv
    before loading wgp. A running worker cannot change profile."""
    running = MagicMock()
    running.poll.return_value = None
    with _saved(""), patch.object(server, "_proc", running), patch.object(
        server, "_proc_kind", "worker"
    ):
        assert (await server.profile_get())["restart_needed"] is True
    with _saved(""):
        assert (await server.profile_get())["restart_needed"] is False


@pytest.mark.asyncio
async def test_only_the_profiles_that_assume_more_memory_are_flagged():
    """A warning, not a veto -- the same stance as the under-provisioned-RAM
    gate, and for the same reason: the owner knows what else the machine does."""
    with _saved(""):
        out = await server.profile_get()
    flagged = {c["value"] for c in out["choices"] if c["heavier_than_auto"]}
    assert flagged == {"1"}, "auto is 2 here, so only 1 assumes more than measured"
    assert len(out["choices"]) == 5
    assert all(c["label"] and c["help"] for c in out["choices"])


@pytest.mark.asyncio
async def test_no_profile_is_called_too_heavy_when_the_memory_was_unreadable(monkeypatch):
    """With nothing measured, `auto` falls back to 4 -- which would otherwise
    have the panel tell the user their machine is short of memory it has just
    said it could not read."""
    monkeypatch.setattr(server, "_MEM_CACHE", None)
    monkeypatch.setattr(launcher, "measure_memory", lambda: (0.0, 0.0))
    with _saved(""):
        out = await server.profile_get()
    assert not any(c["heavier_than_auto"] for c in out["choices"])


@pytest.mark.asyncio
async def test_the_measured_numbers_are_reported():
    """The user is being asked to second-guess a decision. They cannot do that
    without seeing the two numbers it was made from."""
    with _saved(""):
        out = await server.profile_get()
    assert (out["ram_gb"], out["vram_gb"]) == (64.0, 8.0)


# ------------------------------------------------------------------- saving


@pytest.mark.parametrize("bad", ["9", "0", "auto", "4; rm -rf /", "3.0"])
@pytest.mark.asyncio
async def test_a_profile_mmgp_does_not_know_is_refused_and_not_saved(bad):
    """Refused at the click, not silently dropped at the next engine start."""
    mutate = MagicMock()
    with patch.object(server, "_mutate_config", mutate):
        out = await server.profile_set(ProfileBody(memory_profile=bad))
    assert out.status_code == 400
    mutate.assert_not_called()


@pytest.mark.asyncio
async def test_saving_a_profile_records_it():
    cfg = MagicMock()
    cfg.memory_profile = "3"
    with patch.object(server, "_mutate_config", MagicMock(return_value=cfg)) as m, _saved("3"):
        await server.profile_set(ProfileBody(memory_profile="3"))
    applied = MagicMock()
    m.call_args.args[0](applied)
    assert applied.memory_profile == "3"


@pytest.mark.asyncio
async def test_an_empty_string_clears_the_pin_rather_than_being_rejected():
    """"Automatic" has to be reachable from the panel, not only by editing JSON."""
    cfg = MagicMock()
    cfg.memory_profile = ""
    with patch.object(server, "_mutate_config", MagicMock(return_value=cfg)), _saved(""):
        out = await server.profile_set(ProfileBody(memory_profile=""))
    assert out["source"] == "auto"


@pytest.mark.asyncio
async def test_a_value_that_does_not_survive_the_round_trip_is_not_a_success():
    """`save_config` writes `asdict(cfg)`, so a field this panel knows but the
    installed `worker_agent` does not is dropped on the floor. `self_update`
    ships the two separately, which makes that skew reachable."""
    stale = MagicMock()
    stale.memory_profile = ""  # the save did not take
    with patch.object(server, "_mutate_config", MagicMock(return_value=stale)):
        out = await server.profile_set(ProfileBody(memory_profile="5"))
    assert out.status_code == 409
    assert "too old" in out.body.decode()


# --------------------------------------------------------------- old installs


def test_a_config_written_before_this_field_existed_still_loads(tmp_path):
    """`load_config` filters to known fields, so the risk is the other
    direction: an upgrade must not lose the credentials already in the file."""
    import json

    from worker_agent.config import load_config

    p = tmp_path / "config.json"
    p.write_text(json.dumps({"api_key": "k", "user_id": 7, "email": "a@b.c"}), encoding="utf-8")
    cfg = load_config(p)
    assert cfg is not None
    assert cfg.memory_profile == ""
    assert (cfg.api_key, cfg.user_id, cfg.email) == ("k", 7, "a@b.c")
