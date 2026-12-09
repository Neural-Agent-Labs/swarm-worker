"""The envelope around a finished render.

Everything a group says to itself was already encrypted. The artifact was not:
it moved as a plain PUT, guarded by a bearer token that only ever travelled
inside the encrypted channel — but a bearer token caught is a bearer token
held, and holding it meant reading the video.

Most of what follows is failing-closed. A sealed stream that opens is barely
interesting; what matters is that a wrong key, a reordered frame, an injected
one, and above all a *short* one are all refused rather than quietly turned
into a shorter, valid-looking file.
"""

from __future__ import annotations

import os

import pytest

from worker_agent.p2p.blobcrypt import (
    CHUNK,
    MAGIC,
    BlobCryptError,
    blob_key,
    key_from_b64,
    key_to_b64,
    open_bytes,
    seal_bytes,
    seal_file,
)

PSK = b"\x11" * 32


def _sealed(data: bytes, key: bytes) -> bytes:
    return b"".join(seal_bytes(data, key))


@pytest.fixture
def key() -> bytes:
    return blob_key(PSK, "token-1")


# -- it works ---------------------------------------------------------------


def test_a_render_survives_the_round_trip(key):
    data = os.urandom(3 * CHUNK + 7)  # deliberately not a whole number of chunks
    assert open_bytes(_sealed(data, key), key) == data


def test_an_empty_file_is_a_valid_stream(key):
    assert open_bytes(_sealed(b"", key), key) == b""


def test_a_file_on_disk_takes_the_same_path(tmp_path, key):
    f = tmp_path / "out.mp4"
    f.write_bytes(b"video" * 1000)
    assert open_bytes(b"".join(seal_file(f, key)), key) == b"video" * 1000


def test_the_overhead_is_per_chunk_not_per_byte(key):
    """The reason this exists at all rather than base64 through the RPC
    channel, which would have cost a third more bytes and buffered both ends."""
    data = os.urandom(CHUNK)
    sealed = _sealed(data, key)
    assert len(sealed) - len(data) < 100


def test_the_stream_arrives_in_pieces_and_still_opens(key):
    """Real input is whatever httpx hands over, not neat frames."""
    from worker_agent.p2p.blobcrypt import _Opener

    data = os.urandom(2 * CHUNK + 33)
    sealed = _sealed(data, key)
    opener = _Opener(key)
    out = bytearray()
    for i in range(0, len(sealed), 7919):  # a prime, so no boundary ever lines up
        for plain in opener.feed(sealed[i : i + 7919]):
            out += plain
    opener.finish()
    assert bytes(out) == data


# -- it fails closed --------------------------------------------------------


def test_a_wrong_key_opens_nothing(key):
    with pytest.raises(BlobCryptError, match="wrong key or tampered"):
        open_bytes(_sealed(b"secret render", key), blob_key(PSK, "token-2"))


def test_a_truncated_upload_is_an_error_not_a_shorter_video(key):
    """The one an attacker gets for free by hanging up, and the one nobody
    would attribute to an attack: the file just looks corrupt."""
    sealed = _sealed(os.urandom(2 * CHUNK), key)
    with pytest.raises(BlobCryptError, match="truncated"):
        open_bytes(sealed[: len(sealed) // 2], key)


def test_dropping_only_the_terminator_is_still_caught(key):
    sealed = _sealed(b"x" * 4096, key)
    with pytest.raises(BlobCryptError, match="truncated"):
        open_bytes(sealed[:-4133], key)


def test_a_flipped_bit_anywhere_is_caught(key):
    sealed = bytearray(_sealed(b"y" * 5000, key))
    sealed[len(MAGIC) + 30] ^= 0x01
    with pytest.raises(BlobCryptError):
        open_bytes(bytes(sealed), key)


def test_frames_cannot_be_reordered(key):
    """Two chunks, swapped. The counter is in the nonce, so neither opens in
    the other's place."""
    data = b"A" * CHUNK + b"B" * CHUNK
    sealed = _sealed(data, key)
    head = len(MAGIC) + 8
    frame = 4 + CHUNK + 16
    one = sealed[head : head + frame]
    two = sealed[head + frame : head + 2 * frame]
    with pytest.raises(BlobCryptError):
        open_bytes(sealed[:head] + two + one + sealed[head + 2 * frame :], key)


def test_a_frame_from_another_upload_cannot_be_spliced_in(key):
    """Same group, same key material, different token — so a frame captured
    from one job is not usable in another."""
    other = blob_key(PSK, "token-9")
    a = _sealed(b"C" * CHUNK, key)
    b = _sealed(b"D" * CHUNK, other)
    head = len(MAGIC) + 8
    frame = 4 + CHUNK + 16
    with pytest.raises(BlobCryptError):
        open_bytes(a[:head] + b[head : head + frame] + a[head + frame :], key)


def test_bytes_that_are_not_a_sealed_blob_are_rejected_immediately(key):
    with pytest.raises(BlobCryptError, match="not a sealed blob"):
        open_bytes(b"just a plain mp4 file, honest" * 10, key)


def test_a_hostile_length_prefix_does_not_get_to_allocate(key):
    """A four-byte field the sender controls, in front of a buffer. Refused on
    implausibility before anything is reserved for it."""
    sealed = _sealed(b"z" * 100, key)
    head = len(MAGIC) + 8
    with pytest.raises(BlobCryptError, match="implausible"):
        open_bytes(sealed[:head] + b"\xff\xff\xff\xff" + sealed[head + 4 :], key)


def test_trailing_bytes_after_the_end_are_refused(key):
    with pytest.raises(BlobCryptError):
        open_bytes(_sealed(b"w" * 64, key) + b"extra", key)


# -- key derivation ---------------------------------------------------------


def test_every_upload_gets_its_own_key():
    assert blob_key(PSK, "a") != blob_key(PSK, "b")


def test_a_different_group_derives_a_different_key():
    assert blob_key(PSK, "a") != blob_key(b"\x22" * 32, "a")


def test_the_blob_key_is_not_the_psk():
    """It is derived, not reused: the PSK is also an HMAC key for beacons and
    an HKDF salt in the handshake, and one secret doing three jobs directly is
    how one weakness becomes three."""
    assert blob_key(PSK, "a") != PSK


def test_the_key_survives_being_carried_as_text():
    k = blob_key(PSK, "a")
    assert key_from_b64(key_to_b64(k)) == k


def test_the_encoded_key_has_no_padding_to_lose():
    """It travels inside JSON in the RPC channel; `=` padding is the kind of
    thing an intermediate helpfully strips."""
    assert "=" not in key_to_b64(blob_key(PSK, "a"))


# -- the upload path itself -------------------------------------------------


@pytest.mark.asyncio
async def test_an_upload_with_a_key_arrives_sealed(tmp_path, key):
    """The seam where this is actually used. It is also where the first
    version broke: a sync generator as an httpx body does not merely block an
    async client, it is refused outright."""
    import httpx
    import respx

    from worker_agent.p2p.blobcrypt import key_to_b64
    from worker_agent.transport import upload_to_presigned

    f = tmp_path / "out.mp4"
    f.write_bytes(b"rendered frames" * 5000)

    with respx.mock:
        route = respx.put("http://peer/g/blob/tok").mock(return_value=httpx.Response(200))
        await upload_to_presigned(
            "http://peer/g/blob/tok", str(f), "video/mp4", key_to_b64(key)
        )
    body = route.calls.last.request.content
    assert body != f.read_bytes()
    assert open_bytes(body, key) == f.read_bytes()


@pytest.mark.asyncio
async def test_an_upload_without_a_key_is_the_file_itself(tmp_path):
    """The hub path. Object storage behind a signed URL has its own
    encryption, and sealing there would only make the artifact unreadable to
    the consumer that fetches it."""
    import httpx
    import respx

    from worker_agent.transport import upload_to_presigned

    f = tmp_path / "out.mp4"
    f.write_bytes(b"plain bytes" * 1000)

    with respx.mock:
        route = respx.put("https://r2.example.com/x").mock(return_value=httpx.Response(200))
        await upload_to_presigned("https://r2.example.com/x", str(f), "video/mp4")
    assert route.calls.last.request.content == f.read_bytes()
