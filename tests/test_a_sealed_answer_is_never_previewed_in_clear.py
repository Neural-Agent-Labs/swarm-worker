"""The streamed preview of a sealed answer is sealed too.

`/complete` sealed the answer under the key that opened the question, but the
progress tick sent the same words a second earlier in the clear -- the last
tick carrying the whole answer -- so the hub held a plaintext copy of every
encrypted chat turn. Nothing tested the tick.
"""

import asyncio

from worker_agent import content_crypto
from worker_agent.agent import _MAX_PARTIAL_TEXT, _partial_text

PSK = bytes(range(32))


class _Streaming:
    def __init__(self, text):
        self.text = text

    async def result_text(self, _job):
        return self.text


def _preview(text, seal_with):
    return asyncio.run(_partial_text(_Streaming(text), "r1", seal_with))


def test_an_encrypted_job_previews_only_ciphertext():
    sent = _preview("the secret plan", PSK)
    assert sent.startswith(content_crypto.ENVELOPE_PREFIX)
    assert "secret" not in sent
    keys = {content_crypto.key_id(PSK): PSK}
    assert content_crypto.open_text(sent, keys, content_crypto.AAD_RESULT) == "the secret plan"


def test_an_unsealed_job_previews_as_before():
    assert _preview("hello", None) == "hello"


def test_a_sealed_preview_that_outgrows_the_cap_is_left_out_not_cut():
    # Fits in clear, not once sealed (base64 and the envelope add a third).
    text = "x" * (_MAX_PARTIAL_TEXT - 10)
    assert _preview(text, None) == text
    assert _preview(text, PSK) is None
