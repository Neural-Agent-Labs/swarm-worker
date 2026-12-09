"""An edit alias must name a model the engine has, and fit a card we own.

`qwen-image-edit` has been in the spec table since the beginning and has never
once been drained by a worker: neither production card is close to it. So every
Photo Lab edit went to the paid cloud — which ignores the mask, leaving the
recipe compositor as the only thing keeping unbrushed pixels honest.

Nothing was red. The alias was advertised by the hub, priced, and routed; the
worker simply never said it could serve it. That is the failure this file is
about: a model can be *listed* everywhere and still be unreachable, and the only
number that decides it is `vram_gb` compared against `gpu_vram_mb / 1024`.

Two assertions therefore matter more than the rest:

* the `model_type` of every alias exists as `Wan2GP/defaults/<model_type>.json`,
  because an alias pointing at a model the engine does not have is advertised
  exactly like one that works, and fails only once a job has been routed;
* the VRAM figures are checked against the real cards, not asserted to be
  "reasonable". A number that is wrong in the safe direction costs an idle
  model; wrong in the unsafe direction costs a job the hub already committed.

And every `vram_gb` is pinned to a MEASUREMENT, not only to today's card. On
09.09.2026 all nine of them moved, because they had all been the size of the
transformer file and nothing else — while the engine also loads an 8.79 GiB
Qwen2.5-VL text encoder for the qwen family and a 4.56 GiB T5 plus a 1.59 GiB
CLIP for the flux one. `flux-schnell` is the row that shows why this is not
bookkeeping: it said 12, the real figure is 20, and 12 FITS a 16 GB card while
20 does not. It never shipped on that promise only because `_weights_on_disk`
withheld it for want of the files.

`scripts/measure_model_vram.py` reproduces every figure by HTTP HEAD against
the same upstream URLs the engine downloads from. It is a network tool and
therefore not a test; this file is the gate, and it holds the literals.
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

from app.t2i.manager import _SPECS

ENGINE_DEFAULTS = pathlib.Path(__file__).resolve().parents[1] / "Wan2GP" / "defaults"

# The fleet, as the worker's own `detect_gpu()` reports it.
#
# 24503 was WRONG here and the error is worth naming: it is the SUM of the two
# cards (8192 + 16311), the figure the hub's fleet page shows, and it appears
# in older notes as though it were one card. `_fitting_model_aliases` compares
# against ONE card -- `detect_gpu().vram_mb` -- so the number that decides
# whether an alias is advertised is 16311, i.e. 15.93 GB, not 23.93.
#
# Measured 08.09.2026: GPUInfo(index=1, model='NVIDIA GeForce RTX 5060 Ti',
# vram_mb=16311). It is the 16GB variant.
PRODUCTION_CARD_MB = 16311
SMALL_CARD_MB = 8192

SPECS_BY_ALIAS = {s.alias: s for s in _SPECS}

# Every file `engine-model-files.json` names for the alias's `model_type`,
# summed by HTTP HEAD against the engine's own upstream URLs, in GiB, measured
# 09.09.2026 by `scripts/measure_model_vram.py`.
#
# Written here as literals on purpose. Importing the measurement would compare
# the table against itself, which is the exact shape of test that let the old
# numbers stand: a figure that moves together with the thing it checks asserts
# nothing.
MEASURED_GIB = {
    "z-image-turbo": 10.70,
    "z-image-control": 10.70,
    "z-image-base": 10.70,
    "qwen-image-edit": 29.13,
    "qwen-image-edit-2509-int4": 21.83,
    "qwen-image-edit-2511": 29.13,
    "flux-schnell": 17.60,
    "flux-dev-kontext": 17.62,
    "hidream": 11.81,
}

# Activations are not a file, so nothing can HEAD them. This is an allowance,
# and it is named as one rather than folded into the measurements above.
ACTIVATION_ALLOWANCE_GIB = 2


def fits(vram_gb: float | None, card_mb: int) -> bool:
    """The runtime's own test, copied deliberately.

    `runtimes/t2i_runtime.py::_fitting_model_aliases` computes
    `have_gb = gpu_vram_mb / 1024` and drops a model when
    `float(vram) > have_gb`. Reimplementing it here rather than importing keeps
    the assertion honest if someone changes the comparison: this file then goes
    red and says so, instead of silently agreeing with the new behaviour.
    """
    if vram_gb is None:
        return True
    return not (float(vram_gb) > card_mb / 1024)


# ── the alias must name something the engine can actually load ─────────────


def test_there_are_specs_at_all():
    """Control: every assertion below is over `_SPECS` and passes vacuously if
    the table is emptied or renamed."""
    assert len(_SPECS) > 3


@pytest.mark.needs_engine_tree
@pytest.mark.parametrize("spec", _SPECS, ids=lambda s: s.alias)
def test_every_alias_names_a_model_the_engine_defines(spec):
    """A `model_type` with no `defaults/<name>.json` is an alias that advertises
    and then cannot run. The engine tree is gitignored, so this runs on a
    developer machine or the worker -- which is also the only place it matters.
    """
    assert (ENGINE_DEFAULTS / f"{spec.model_type}.json").is_file(), spec.model_type


@pytest.mark.needs_engine_tree
def test_the_int4_checkpoint_in_the_manifest_is_the_one_the_engine_downloads():
    """The two-spellings guard.

    The curated manifest names files so the installer can fetch and verify them;
    the engine names the same file in its own `URLs`. Two hand-written spellings
    of one filename drift silently, and the symptom is a worker that downloads a
    checkpoint the engine then re-downloads or, worse, cannot find.
    """
    engine_def = json.loads(
        (ENGINE_DEFAULTS / "qwen_image_edit_plus_20B_nunchaku_r128_int4.json").read_text(
            encoding="utf-8"
        )
    )
    engine_files = {url.rsplit("/", 1)[-1] for url in engine_def["model"]["URLs"]}

    manifest = json.loads(
        (pathlib.Path(__file__).resolve().parents[1] / "worker-models.curated.json").read_text(
            encoding="utf-8"
        )
    )
    listed = set(manifest["required"]["image_edit_qwen_2509_int4"]["files"])

    assert listed == engine_files, (listed, engine_files)


# ── the numbers, against the cards we own ──────────────────────────────────


def test_no_edit_model_fits_the_card_we_own_and_that_is_the_honest_state():
    """This assertion was written backwards first, and the correction is the
    point of the file.

    It used to read "an edit model finally fits the production card" and passed
    against `PRODUCTION_CARD_MB = 24503` -- the two cards added together. The
    real card is 16311 MB (15.93 GB), so nothing here fits it, and the earlier
    version was green only because it compared one of my constants against
    another of my constants.

    Measured on the machine 08.09.2026, running the INT4 alias for real through
    the local engine: it does not merely fail the arithmetic, it OOMs. The
    engine pinned 12244 MB of transformer to reserved RAM, streamed it in a
    202 MB shuttle, and then died inside the Qwen2.5-VL text encoder with
    `torch.AcceleratorError: CUDA error: out of memory` -- before the DiT ran a
    single step. The card also hosts the owner's desktop (~9 GB resident), and
    `nunchaku` kernels are not installed, so the INT4 path falls back to Python.

    So the entries stay listed and stay unadvertised. That is the whole
    behaviour: the hub can price and route them, and this worker says no.
    """
    editors = [s for s in _SPECS if s.supports_inpaint]
    assert editors, "no inpaint-capable alias at all"
    usable = [s.alias for s in editors if fits(s.vram_gb, PRODUCTION_CARD_MB)]
    assert usable == [], f"an edit model now claims to fit 15.93 GB: {usable}"


def test_kontext_is_the_closest_edit_model_and_is_named():
    """Control on the above: it must be false for the RIGHT reason.

    An empty `usable` list would also be produced by deleting the edit entries,
    so pin that they exist and which one is the nearest miss -- that is the row
    that becomes advertisable the moment a bigger card joins, so it is the row
    a reader will act on.

    It is `flux-dev-kontext` at 20, not the INT4 qwen at 24, and that changed
    with the measurement: on the old transformer-only numbers the INT4 row
    (16) looked like the cheapest edit path and Kontext was not listed at all.
    """
    spec = SPECS_BY_ALIAS["flux-dev-kontext"]
    assert spec.supports_inpaint
    assert spec.vram_gb == 20
    editors = {s.alias: s.vram_gb for s in _SPECS if s.supports_inpaint}
    assert min(editors, key=lambda a: editors[a]) == "flux-dev-kontext"
    assert editors["qwen-image-edit-2509-int4"] == 24


def test_kontext_shares_the_flux_encoder_and_is_a_dit_apart_from_schnell():
    """Why Kontext is the cheap one, stated as an assertion rather than prose.

    It is the `flux_schnell` file set with a different transformer: same T5,
    same CLIP, same VAE. So on a machine that already carries flux-schnell the
    marginal download is one 11.15 GiB file, and the two `vram_gb` figures are
    within a rounding step of each other by construction.

    Pinned because the tempting simplification -- giving Kontext its own
    encoder entry, or copying the qwen family's -- would silently double the
    download and move the figure by 4.5 GiB without anything going red.
    """
    snapshot = json.loads(
        (pathlib.Path(__file__).resolve().parents[1] / "engine-model-files.json").read_text(
            encoding="utf-8"
        )
    )
    models = snapshot["models"]
    assert "flux_dev_kontext" in models, "no snapshot entry: the alias would be withheld"

    def shared(model_type):
        return {
            f["path"]
            for f in models[model_type]["files"]
            if "kontext" not in f["path"] and "schnell" not in f["path"]
        }

    assert shared("flux_dev_kontext") == shared("flux_schnell")
    assert shared("flux_dev_kontext"), "an empty set would make the above vacuous"

    kontext_dit = [f for f in models["flux_dev_kontext"]["files"] if "kontext" in f["path"]]
    assert len(kontext_dit) == 1, kontext_dit
    # The bf16 build is an equally loadable alternative for anyone who set a
    # different quantisation -- and is 22.17 GiB, which is why it is not the
    # one the figure is taken from.
    assert kontext_dit[0]["any_of"] == ["ckpts/flux1_kontext_dev_bf16.safetensors"]


def test_the_original_bf16_edit_model_still_does_not_fit():
    """Negative control, and it guards a tempting non-fix.

    The cheap way to make the test above pass is to lower `qwen-image-edit`'s
    figure to something that fits. The whole path measures 29.13 GiB, so that
    would only move the failure from "never advertised" to "advertised, then
    OOM on a job the hub already routed here" -- strictly worse, because the
    second one costs a user's job rather than nothing.
    """
    assert not fits(SPECS_BY_ALIAS["qwen-image-edit"].vram_gb, PRODUCTION_CARD_MB)


def test_the_2511_entry_is_listed_but_deliberately_not_offered_here():
    """29.13 GiB of files plus activations does not fit 15.93 GB.

    It is in the table so the hub can price and route it the day a bigger card
    joins, and it must NOT advertise before then. Both halves are the assertion.

    The figure is pinned to the measurement rather than only tested against
    this card, and a surviving mutant is why: lowering 24 to 16 still does not
    fit 15.93 GB, so "does not advertise here" stays true while the number
    becomes a lie. It would only be found on the bigger card -- which is the
    single card this row exists for.
    """
    spec = SPECS_BY_ALIAS["qwen-image-edit-2511"]
    assert spec.supports_inpaint
    assert spec.vram_gb == 32, "29.13 GiB of files plus an activation allowance"
    assert not fits(spec.vram_gb, PRODUCTION_CARD_MB)


def test_nothing_heavy_is_offered_to_the_small_card():
    """The 3070 is 8 GB. No edit model fits it, and claiming otherwise would
    hand it jobs it cannot finish."""
    for spec in _SPECS:
        if spec.supports_inpaint:
            assert not fits(spec.vram_gb, SMALL_CARD_MB), spec.alias


# ── the distilled checkpoint is not the bf16 one with a different name ─────


def test_the_lightning_checkpoint_keeps_its_own_step_count():
    """4 steps at guidance 1.0 is what this checkpoint was distilled for.

    Copying the bf16 entry's 25/4.0 would still produce images -- slowly, and
    off the distribution it was trained for. That is the kind of wrong that
    looks like a working model and reads as "the new one is worse".
    """
    spec = SPECS_BY_ALIAS["qwen-image-edit-2509-int4"]
    assert spec.default_steps == 4
    assert spec.default_guidance == 1.0

    bf16 = SPECS_BY_ALIAS["qwen-image-edit"]
    assert (bf16.default_steps, bf16.default_guidance) == (25, 4.0)


# ── every figure is a measurement, and the same one ────────────────────────


@pytest.mark.parametrize("spec", _SPECS, ids=lambda s: s.alias)
def test_every_vram_figure_is_its_measured_file_set(spec):
    """One rule for the whole table, applied to every row.

        vram_gb == ceil(measured GiB) + ACTIVATION_ALLOWANCE_GIB

    The old table had two conventions in it at once -- some rows were the
    transformer in decimal GB, some were a round guess -- and a table with two
    conventions cannot be checked at all, only spot-checked. Measured against
    the engine's own upstream URLs by `scripts/measure_model_vram.py`.
    """
    measured = MEASURED_GIB[spec.alias]
    assert spec.vram_gb == math.ceil(measured) + ACTIVATION_ALLOWANCE_GIB, (
        spec.alias,
        measured,
    )


def test_the_measured_table_covers_every_alias():
    """Control: the parametrised test above passes vacuously for an alias that
    is not in `MEASURED_GIB`, because it would never be measured at all."""
    assert set(MEASURED_GIB) == {s.alias for s in _SPECS}


def test_the_figure_is_the_whole_file_set_not_the_transformer():
    """The defect itself, pinned so it cannot come back.

    Every one of these aliases loads a text encoder that is a separate file and
    a large fraction of the total, and every one of the old figures left it
    out. Asserting the gap directly -- rather than only asserting today's
    literals -- means a future edit that re-derives a number from the
    transformer alone goes red with the reason attached.
    """
    # qwen family: 8.79 GiB of Qwen2.5-VL on top of the DiT.
    int4 = SPECS_BY_ALIAS["qwen-image-edit-2509-int4"]
    assert int4.vram_gb > 12 + ACTIVATION_ALLOWANCE_GIB, (
        "11.79 GiB INT4 DiT + 8.79 GiB text encoder, not the DiT alone"
    )
    # flux family: 4.56 GiB T5 + 1.59 GiB CLIP on top of the DiT.
    schnell = SPECS_BY_ALIAS["flux-schnell"]
    assert schnell.vram_gb > 12 + ACTIVATION_ALLOWANCE_GIB, (
        "this is the row where the old 12 FIT a 16 GB card and the truth does not"
    )
    assert not fits(schnell.vram_gb, PRODUCTION_CARD_MB), (
        "flux-schnell was advertisable on the 5060 Ti at a figure 8 GiB short"
    )


def test_no_figure_is_below_its_own_transformer():
    """A cheap floor that survives the table being re-derived.

    Nothing here can be smaller than the single largest file it downloads, so
    this holds no matter which convention a future author picks -- while the
    literal assertions above only hold for this one.
    """
    for alias, measured in MEASURED_GIB.items():
        assert SPECS_BY_ALIAS[alias].vram_gb >= measured, alias


def test_every_alias_is_unique():
    """Two specs with one alias means the hub routes to whichever the list
    happens to yield first."""
    aliases = [s.alias for s in _SPECS]
    assert len(aliases) == len(set(aliases)), aliases
