"""Which of a machine's cards this worker may use, and who decides.

`test_one_gpu_probe.py` is about reading the cards correctly. This file is
about the next question, which that one deliberately left open: on a machine
with two usable cards, *choosing* one of them is not the worker's decision to
take silently.

Three rules, and every test below is one of them:

1. The default is EVERY card. Ranking by VRAM stays, because a model loads
   onto one card and something has to answer "will it fit", but ranking a list
   is not the same as retiring the cards below the top of it.
2. The operator overrides it in one place, `NAL_NET_GPUS`, and may spell a
   card three ways: its UUID, its `nvidia-smi` index, or part of its name.
   Nothing in the worker hardcodes a card, a vendor or an index.
3. A capability is offered when ANY selected card can honour it -- not when
   the biggest one can. The two answers differ on exactly the machine this
   matters on, and the earlier code got it wrong in both available directions.
"""

from __future__ import annotations

import subprocess

import pytest

from worker_agent import gpu as gpu_mod

# Driver order puts the small card first; VRAM order puts the big one first;
# and compute capability agrees with NEITHER -- the small card is the modern
# one here. A machine where all three orders coincide cannot tell a correct
# implementation from three different wrong ones.
UUID_NEW = "GPU-11111111-2222-3333-4444-555555555555"
UUID_BIG = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
# index 0: 16 GB Blackwell (compute 12.0) -- can run NVFP4, is not the biggest
# index 1: 24 GB Ada       (compute  8.9) -- is the biggest, cannot run NVFP4
MIXED = (
    f"0,NVIDIA GeForce RTX 5060 Ti,16311,581.15,{UUID_NEW},12.0\n"
    f"1,NVIDIA GeForce RTX 4090,24564,581.15,{UUID_BIG},8.9"
)
MIXED_NO_CAP = (
    f"0,NVIDIA GeForce RTX 5060 Ti,16311,581.15,{UUID_NEW}\n"
    f"1,NVIDIA GeForce RTX 4090,24564,581.15,{UUID_BIG}"
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """No cached probe and no inherited selection.

    Selection reads the real environment, so without this a developer who has
    pinned their own machine runs a different suite from CI -- and the tests
    that change are precisely the ones about which card is chosen.
    """
    monkeypatch.delenv(gpu_mod.GPU_SELECT_ENV, raising=False)
    gpu_mod.reset_probe_cache()
    yield
    gpu_mod.reset_probe_cache()


@pytest.fixture
def machine(monkeypatch):
    """A two-card machine. `nvidia-smi` answers with or without `compute_cap`
    depending on what was asked, exactly as the real one does."""

    def run(cmd, **_):
        wants_cap = any("compute_cap" in part for part in cmd)
        return subprocess.CompletedProcess(
            cmd, 0, MIXED if wants_cap else MIXED_NO_CAP, "")

    monkeypatch.setattr(gpu_mod.subprocess, "run", run)
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    gpu_mod.reset_probe_cache()


def _select(monkeypatch, value: str):
    monkeypatch.setenv(gpu_mod.GPU_SELECT_ENV, value)
    gpu_mod.reset_probe_cache()


# ------------------------------------------------------- 1. the default is all


def test_by_default_every_card_is_usable(machine):
    """The regression that motivated all of this: a two-card machine that
    offered one card's worth of work."""
    assert [g.model for g in gpu_mod.selected_gpus()] == [
        "NVIDIA GeForce RTX 4090",
        "NVIDIA GeForce RTX 5060 Ti",
    ]


def test_the_default_is_still_ranked_by_vram(machine):
    """Plural does not mean unordered. `best_gpu` and the download-size gate
    both need a first element and it must be the largest card."""
    assert gpu_mod.selected_gpus()[0].vram_mb == 24564
    assert gpu_mod.best_gpu().vram_mb == 24564


def test_all_is_spelled_out_as_well_as_defaulted(machine, monkeypatch):
    _select(monkeypatch, "all")
    assert len(gpu_mod.selected_gpus()) == 2


# ------------------------------------------------------ 2. the operator's word


def test_a_card_can_be_named_by_uuid(machine, monkeypatch):
    """The spelling that matters, because it is the only one that survives
    crossing into CUDA's enumeration."""
    _select(monkeypatch, UUID_NEW)
    assert [g.uuid for g in gpu_mod.selected_gpus()] == [UUID_NEW]


def test_a_card_can_be_named_by_nvidia_smi_index(machine, monkeypatch):
    """Convenient, and safe as a *selector* because selection and `nvidia-smi`
    share one enumeration. It is never passed on to CUDA -- see
    `test_pinning_is_by_uuid_never_by_index`."""
    _select(monkeypatch, "1")
    assert [g.model for g in gpu_mod.selected_gpus()] == ["NVIDIA GeForce RTX 4090"]


def test_a_card_can_be_named_by_part_of_its_name(machine, monkeypatch):
    _select(monkeypatch, "5060")
    assert [g.uuid for g in gpu_mod.selected_gpus()] == [UUID_NEW]


def test_naming_a_card_by_name_is_case_insensitive(machine, monkeypatch):
    _select(monkeypatch, "rtx 4090")
    assert [g.uuid for g in gpu_mod.selected_gpus()] == [UUID_BIG]


def test_several_cards_can_be_named_at_once(machine, monkeypatch):
    """The user's actual requirement: more than one card working, chosen
    explicitly rather than by whatever the driver enumerated."""
    _select(monkeypatch, f"{UUID_BIG},5060")
    assert {g.uuid for g in gpu_mod.selected_gpus()} == {UUID_BIG, UUID_NEW}


def test_a_card_named_twice_is_selected_once(machine, monkeypatch):
    """`0` and `5060` are the same card here. Duplicates would double it into
    `CUDA_VISIBLE_DEVICES`, which CUDA reads as two devices."""
    _select(monkeypatch, "0,5060")
    assert [g.uuid for g in gpu_mod.selected_gpus()] == [UUID_NEW]


def test_selection_survives_a_name_for_a_card_that_is_gone(machine, monkeypatch, caplog):
    """A config naming a card someone removed costs that card, not the machine.

    Failing here would take a worker offline over a stale setting, which is the
    opposite of the failure being fixed.
    """
    _select(monkeypatch, f"{UUID_BIG},GPU-deadbeef-0000-0000-0000-000000000000")
    with caplog.at_level("WARNING"):
        chosen = gpu_mod.selected_gpus()
    assert [g.uuid for g in chosen] == [UUID_BIG]
    assert "deadbeef" in caplog.text


def test_a_selection_matching_nothing_falls_back_to_every_card(machine, monkeypatch, caplog):
    """A worker with no GPU at all is a worse outcome than a worker that
    ignored a typo, and the log line is what tells the operator which
    happened."""
    _select(monkeypatch, "Radeon")
    with caplog.at_level("WARNING"):
        chosen = gpu_mod.selected_gpus()
    assert len(chosen) == 2
    assert "Radeon" in caplog.text


def test_an_empty_setting_is_not_an_empty_selection(machine, monkeypatch):
    """`NAL_NET_GPUS=` is what a shell leaves behind when a variable is
    cleared badly. It must mean "unset", not "no cards"."""
    _select(monkeypatch, "   ")
    assert len(gpu_mod.selected_gpus()) == 2


# -------------------------------------------------------------- 3. the pinning


def test_pinning_is_by_uuid_never_by_index(machine, monkeypatch):
    """`CUDA_VISIBLE_DEVICES` indexes the CUDA driver's enumeration and this
    module reads NVML's. An earlier index-based attempt was reverted for
    exactly that, so this pins the spelling rather than the value."""
    _select(monkeypatch, "0")
    assert gpu_mod.cuda_visible_devices() == UUID_NEW


def test_pinning_several_cards_lists_them_biggest_first(monkeypatch):
    """Two of three cards, so this is a real restriction rather than a no-op.

    Order is not cosmetic: the engine defaults to `cuda:0`, and once pinned
    `cuda:0` is the first name in this list -- so the largest selected card is
    the one a single-device engine loads onto.
    """
    third = "GPU-99999999-9999-9999-9999-999999999999"
    monkeypatch.setattr(
        gpu_mod.subprocess, "run",
        lambda cmd, **_: subprocess.CompletedProcess(
            cmd, 0, MIXED_NO_CAP + f"\n2,NVIDIA GeForce GTX 1050,4096,581.15,{third}", ""))
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    _select(monkeypatch, f"5060,{UUID_BIG}")
    assert gpu_mod.cuda_visible_devices() == f"{UUID_BIG},{UUID_NEW}"


def test_naming_every_card_is_the_same_as_naming_none(machine, monkeypatch):
    """Selection restricts; it does not reorder.

    Pinning a set that is already the whole machine buys nothing and costs
    something: it would impose VRAM order on `cuda:0`, and CUDA's own default
    ordering is FASTEST_FIRST, which is a better answer than "biggest" and not
    ours to overrule. An operator who names every card has excluded nothing.
    """
    _select(monkeypatch, f"{UUID_BIG},{UUID_NEW}")
    assert len(gpu_mod.selected_gpus()) == 2
    assert gpu_mod.cuda_visible_devices() == ""


def test_selecting_everything_pins_nothing(machine):
    """The engine is pinned; the agent's children are not, and some of them
    (`ollama serve`, `device_map="auto"`) legitimately want the whole machine.
    An empty string is how "do not pin" is said, so the ordinary install sets
    no variable and behaves exactly as it did before this existed."""
    assert gpu_mod.cuda_visible_devices() == ""


def test_a_machine_with_no_cards_pins_nothing(monkeypatch):
    """Not `CUDA_VISIBLE_DEVICES=""`, which means "hide every GPU" and would
    turn a driver hiccup into a CPU-only engine."""
    monkeypatch.setattr(
        gpu_mod.subprocess, "run",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(gpu_mod, "_CACHE_TTL", 0.0)
    assert gpu_mod.cuda_visible_devices() == ""


# --------------------------------------------- 4. capability is a set property


def test_nvfp4_is_offered_when_the_smaller_card_is_the_modern_one(machine):
    """The bug, stated as the machine it happens on.

    `torch.cuda.get_device_capability()` answers for `cuda:0` and `best_gpu`
    answers for the largest card. Here those are two different wrong answers:
    the card that can run NVFP4 is neither the driver's first nor the biggest.
    Getting this wrong dropped `ltx2.5-nvfp4` -- the only video slug this
    worker and the hub's catalog have in common -- so the machine advertised
    no routable video model and submitted jobs sat `pending` with the GPU idle.
    """
    from runtimes.wan2gp_runtime import Wan2GPAdapter

    assert Wan2GPAdapter.__dict__["_supports_nvfp4"](object()) is True


def test_nvfp4_is_refused_when_no_selected_card_can_run_it(machine, monkeypatch):
    """The control. Excluding the Blackwell card must withdraw the capability,
    or the check is just returning True.

    Fails CLOSED by design: wrongly claiming NVFP4 costs real jobs, wrongly
    denying it costs only that variant. `torch` is absent in this environment,
    so the fallback path is exercised as it would be on a CPU box.
    """
    from runtimes.wan2gp_runtime import Wan2GPAdapter

    _select(monkeypatch, UUID_BIG)
    assert Wan2GPAdapter.__dict__["_supports_nvfp4"](object()) is False
