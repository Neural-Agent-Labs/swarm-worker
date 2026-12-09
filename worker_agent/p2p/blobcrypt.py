"""Encrypting the artifact, not just the conversation about it.

Group RPC has been encrypted from the start: prompts, parameters, job state,
every control message. The artifact itself was not. It moved as a plain PUT to
a peer-local URL, guarded by a single-use 256-bit token that only ever travels
inside the encrypted channel -- but a token is a bearer credential, and anyone
who caught one read the video.

The obvious fix, base64 through the existing JSON channel, costs a third more
bytes and buffers the whole file at both ends. A render is measured in
gigabytes; that is not a trade worth making. So the bytes keep their own path
and get their own envelope: a chunked AEAD stream under a key derived from the
group's PSK, streamed in fixed-size frames so neither side ever holds more than
one chunk.

Wire format
-----------
    magic    8 bytes   b"NALBLOB1"
    prefix   8 bytes   random, per upload
    frames   repeated  4-byte big-endian ciphertext length, then ciphertext

Each frame's nonce is `prefix || counter` and its AAD is a single byte: 0 for a
data frame, 1 for the terminator. The stream ends with a terminator frame whose
plaintext is empty.

That last detail is the point of the design rather than a flourish. AES-GCM
already makes a modified frame unopenable, and the counter in the nonce already
makes a reordered or replayed frame unopenable. What neither does is notice a
stream that simply *stops* -- a truncated upload would otherwise decrypt
perfectly into a shorter, valid-looking file, which for a video is a corruption
nobody would attribute to an attack. Requiring an authenticated terminator
turns "the file ends early" into an error at the point of reading.

What this does and does not protect
-----------------------------------
Every member of a group holds the PSK, so this is not secrecy between members
-- inside a trusted group there is nothing to hide from each other, which is
what makes it a trusted group. It is secrecy from everyone else: someone who
captured a blob token, an operator of the machine relaying the bytes, anything
sitting on the wire. Those are exactly the parties the group model does not
extend trust to, and until now they were the ones who could read the results.
"""

from __future__ import annotations

import base64
import binascii
import os
import struct
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

__all__ = [
    "CHUNK",
    "MAGIC",
    "BlobCryptError",
    "blob_key",
    "key_to_b64",
    "key_from_b64",
    "seal_file",
    "seal_bytes",
    "open_stream",
    "open_bytes",
]

MAGIC = b"NALBLOB1"
_PREFIX = 8
_COUNTER = 4
_TAG = 16
_INFO = b"nal-group-blob-v1"

# 1 MiB. Large enough that the per-frame overhead (20 bytes) is noise on a
# video, small enough that a worker on a small machine never holds much.
CHUNK = 1 << 20

_DATA = b"\x00"
_LAST = b"\x01"


class BlobCryptError(Exception):
    """A sealed blob that cannot be trusted: wrong key, tampered, or truncated."""


def blob_key(psk: bytes, token: str) -> bytes:
    """The key for one upload.

    Salted with the blob token, so every upload gets a distinct key even though
    the group has one PSK. That matters for nonce hygiene: the prefix is random
    per upload, but a per-upload key means a prefix collision between two
    uploads is not a nonce reuse under the same key either.

    The `info` string keeps this separate from the session handshake and the
    rendezvous envelope, which derive from the same PSK for different jobs.
    """
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=token.encode("utf-8"),
        info=_INFO,
    ).derive(psk)


def key_to_b64(key: bytes) -> str:
    return base64.urlsafe_b64encode(key).decode().rstrip("=")


def key_from_b64(text: str) -> bytes:
    """Decode a key, raising this module's error rather than someone else's.

    Callers catch `BlobCryptError`; a malformed key used to surface as a
    `ValueError` out of `AESGCM.__init__`, which meant a fetch with a mistyped
    key produced a traceback instead of a sentence.
    """
    try:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (ValueError, binascii.Error) as e:
        raise BlobCryptError("that is not a valid blob key") from e
    if len(raw) != 32:
        raise BlobCryptError("a blob key is 32 bytes")
    return raw


def _nonce(prefix: bytes, counter: int) -> bytes:
    return prefix + struct.pack(">I", counter)


def _seal(reader: Iterator[bytes], key: bytes) -> Iterator[bytes]:
    aes = AESGCM(key)
    prefix = os.urandom(_PREFIX)
    yield MAGIC + prefix
    counter = 0
    for plain in reader:
        if not plain:
            continue
        ct = aes.encrypt(_nonce(prefix, counter), plain, _DATA)
        yield struct.pack(">I", len(ct)) + ct
        counter += 1
    ct = aes.encrypt(_nonce(prefix, counter), b"", _LAST)
    yield struct.pack(">I", len(ct)) + ct


def seal_file(path: Path | str, key: bytes, *, chunk: int = CHUNK) -> Iterator[bytes]:
    """Yield the sealed stream for a file on disk.

    A generator rather than a bytes return: the caller feeds it straight to an
    HTTP body, so a 4 GB render never exists in memory as a 4 GB object.
    """

    def read() -> Iterator[bytes]:
        with open(path, "rb") as fh:
            while True:
                data = fh.read(chunk)
                if not data:
                    return
                yield data

    yield from _seal(read(), key)


def seal_bytes(data: bytes, key: bytes, *, chunk: int = CHUNK) -> Iterator[bytes]:
    """`seal_file` for something already in memory."""
    return _seal((data[i : i + chunk] for i in range(0, len(data), chunk)), key)


class _Opener:
    """Incremental reader: fed arbitrary byte runs, yields plaintext.

    Written as a feed-and-drain object rather than a generator over a stream so
    it can sit behind either an httpx response iterator or a plain file, which
    is the difference between one implementation and two.
    """

    def __init__(self, key: bytes) -> None:
        self._aes = AESGCM(key)
        self._buf = bytearray()
        self._prefix: bytes | None = None
        self._counter = 0
        self._done = False

    def feed(self, data: bytes) -> Iterator[bytes]:
        if self._done and data:
            raise BlobCryptError("bytes after the end of the stream")
        self._buf += data
        if self._prefix is None:
            head = len(MAGIC) + _PREFIX
            if len(self._buf) < head:
                return
            if bytes(self._buf[: len(MAGIC)]) != MAGIC:
                raise BlobCryptError("not a sealed blob")
            self._prefix = bytes(self._buf[len(MAGIC) : head])
            del self._buf[:head]
        while True:
            if len(self._buf) < 4:
                return
            (length,) = struct.unpack(">I", bytes(self._buf[:4]))
            if length < _TAG or length > (CHUNK + _TAG) * 4:
                # Not a judgement call about size -- a length this far outside
                # what a sealed stream can contain means the bytes are not one,
                # and refusing here avoids allocating on a hostile number.
                raise BlobCryptError("implausible frame length")
            if len(self._buf) < 4 + length:
                return
            frame = bytes(self._buf[4 : 4 + length])
            del self._buf[: 4 + length]
            nonce = _nonce(self._prefix, self._counter)
            try:
                plain = self._aes.decrypt(nonce, frame, _DATA)
            except InvalidTag:
                try:
                    plain = self._aes.decrypt(nonce, frame, _LAST)
                except InvalidTag as exc:
                    raise BlobCryptError(
                        "blob failed authentication: wrong key or tampered"
                    ) from exc
                if plain:
                    raise BlobCryptError("terminator frame carried data") from None
                self._done = True
                return
            self._counter += 1
            yield plain

    def finish(self) -> None:
        """Assert the stream ended where it said it would."""
        if not self._done:
            raise BlobCryptError("blob ended without its terminator: truncated upload")
        if self._buf:
            raise BlobCryptError("trailing bytes after the terminator")


async def open_stream(chunks: AsyncIterator[bytes], key: bytes) -> AsyncIterator[bytes]:
    """Decrypt an async byte stream, raising rather than yielding a short file."""
    opener = _Opener(key)
    async for data in chunks:
        for plain in opener.feed(data):
            yield plain
    opener.finish()


def open_bytes(data: bytes, key: bytes) -> bytes:
    """The whole-file form, for tests and for anything already in memory."""
    opener = _Opener(key)
    out = bytearray()
    for plain in opener.feed(data):
        out += plain
    opener.finish()
    return bytes(out)
