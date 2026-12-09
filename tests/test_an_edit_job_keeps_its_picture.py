"""An edit job must not turn into a generation because of a key name.

The hub passes a submitter's `params` through untouched, so the runtime adapter
is where two vocabularies meet. Four of the five runtimes already knew that and
read a whole family of names:

    # runtimes/{inpaint,enhance,pose,segment}_runtime.py
    _IMAGE_PARAM_KEYS = ("image_b64", "image", "reference_image_b64", "reference_image")

`t2i_runtime` — the one an image EDIT actually lands on — read only
`reference_image` / `reference_image_b64`. And `image_b64` is not an exotic
spelling: it is the name nal-net's own catalog demands of an edit model
(`model_routing._IMAGE_TO_EDIT` = image_url | image_b64), the name its cloud
bridge reads, and the name the Photo Lab batch path has always sent.

So a Photo Lab edit that reached a local worker lost its picture here and was
posted to the engine as plain text-to-image. Nothing failed: the job completed,
the user got a whole new frame in place of an edit, and "the model repainted it
from the motif" is exactly what that looks like from the outside.

Controls: an adapter that read only `image_b64` and one that read only
`reference_image_b64` each fail a test here, and a t2i job with no picture at
all must still submit cleanly.
"""

from __future__ import annotations

import httpx
import pytest
import respx

URL = "http://localhost:8050/api/t2i/generate"
IMG = "aW1hZ2UtYnl0ZXM="
MASK = "bWFzay1ieXRlcw=="


async def _payload(params: dict) -> dict:
    """Submit through the adapter and return what it posted to the engine."""
    from runtimes.t2i_runtime import T2IAdapter

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"job_id": "job-1"})

    respx.post(URL).mock(side_effect=handler)
    await T2IAdapter().submit("image_edit", params)
    import json

    return json.loads(seen[0].content)


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["image_b64", "image", "reference_image_b64", "reference_image"])
async def test_the_picture_survives_whichever_name_it_arrived_under(key):
    payload = await _payload({"prompt": "warm the skin", key: IMG})
    assert payload["reference_image"] == IMG, (
        f"a job naming its picture {key!r} reached the engine with no reference "
        "image — it renders a brand new frame and reports success"
    )


@respx.mock
@pytest.mark.asyncio
async def test_the_mask_survives_either_of_its_names():
    for key in ("mask_b64", "mask"):
        payload = await _payload({"prompt": "warm the skin", "image_b64": IMG, key: MASK})
        assert payload["mask"] == MASK


@respx.mock
@pytest.mark.asyncio
async def test_a_text_to_image_job_still_submits_with_no_picture():
    # Control: absence is legal on this endpoint — it serves t2i too. An
    # adapter that started demanding an image would break every prompt-only
    # job, which is most of them.
    payload = await _payload({"prompt": "a lighthouse at dusk"})
    assert "reference_image" not in payload
    assert "mask" not in payload
    assert payload["prompt"] == "a lighthouse at dusk"


@respx.mock
@pytest.mark.asyncio
async def test_an_empty_value_is_not_a_picture():
    # A key present and empty is what a bug upstream produces. Forwarding "" as
    # the reference image makes the engine render t2i anyway — the same silent
    # repaint, one step further along and harder to trace.
    payload = await _payload({"prompt": "warm the skin", "image_b64": "", "mask_b64": ""})
    assert "reference_image" not in payload
    assert "mask" not in payload


@respx.mock
@pytest.mark.asyncio
async def test_an_edit_with_no_mask_does_not_acquire_one():
    # The other direction of the same shared-list mistake. A whole-frame i2i
    # edit carries a picture and no mask; handing the picture over as the mask
    # tells the engine to inpaint everywhere the photo is bright, which is a
    # result, just not anyone's.
    payload = await _payload({"prompt": "warm the skin", "image_b64": IMG})
    assert payload["reference_image"] == IMG
    assert "mask" not in payload


@respx.mock
@pytest.mark.asyncio
async def test_the_picture_wins_over_a_mask_carried_beside_it():
    # An edit sends both. A lookup that took whichever blob came first out of
    # one shared list would hand the mask over to be edited and drop the photo.
    payload = await _payload({"prompt": "warm the skin", "image_b64": IMG, "mask_b64": MASK})
    assert payload["reference_image"] == IMG
    assert payload["mask"] == MASK
