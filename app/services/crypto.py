"""Chunked AES-256-GCM encryption for generated content.

File format:
  header: uint32 chunk_count (big-endian)
  per chunk:
    nonce: 12 bytes (random 8 + chunk_index 4)
    ct_len: uint32 big-endian (ciphertext + 16-byte tag length)
    ct: ct_len bytes

AAD (Additional Authenticated Data) binds encryption to a job_id,
preventing replay/swap between jobs.
"""
from __future__ import annotations

import logging
import os
import struct
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger(__name__)

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB
_NONCE_SIZE = 12


class JobCrypto:
    """Stateless chunked encryption for job outputs."""

    @staticmethod
    def generate_key() -> bytes:
        """Generate a random 256-bit AES key."""
        return AESGCM.generate_key(bit_length=256)

    @staticmethod
    def encrypt_file(
        source: Path, dest: Path, key: bytes, aad: bytes | None = None,
    ) -> None:
        """Encrypt a file in 16MB chunks with AES-256-GCM."""
        aesgcm = AESGCM(key)
        file_size = source.stat().st_size
        chunk_count = max(1, (file_size + CHUNK_SIZE - 1) // CHUNK_SIZE)

        with open(source, "rb") as fin, open(dest, "wb") as fout:
            # Header: chunk count
            fout.write(struct.pack(">I", chunk_count))

            for idx in range(chunk_count):
                plaintext = fin.read(CHUNK_SIZE)
                if not plaintext:
                    plaintext = b""

                # Nonce: 8 random bytes + 4-byte chunk index (prevents reuse)
                nonce = os.urandom(8) + struct.pack(">I", idx)

                # AAD includes chunk index to prevent chunk reordering
                chunk_aad = (aad or b"") + struct.pack(">I", idx)

                ct = aesgcm.encrypt(nonce, plaintext, chunk_aad)

                # Write: nonce + length + ciphertext
                fout.write(nonce)
                fout.write(struct.pack(">I", len(ct)))
                fout.write(ct)

    @staticmethod
    def decrypt_file(
        source: Path, key: bytes, aad: bytes | None = None,
    ) -> bytes:
        """Decrypt a chunked encrypted file. Returns plaintext bytes."""
        aesgcm = AESGCM(key)
        parts: list[bytes] = []

        with open(source, "rb") as fin:
            header = fin.read(4)
            if len(header) < 4:
                raise ValueError("Truncated encrypted file header")
            chunk_count = struct.unpack(">I", header)[0]

            for idx in range(chunk_count):
                nonce = fin.read(_NONCE_SIZE)
                ct_len_raw = fin.read(4)
                if len(nonce) < _NONCE_SIZE or len(ct_len_raw) < 4:
                    raise ValueError(f"Truncated chunk {idx}")
                ct_len = struct.unpack(">I", ct_len_raw)[0]
                ct = fin.read(ct_len)
                if len(ct) < ct_len:
                    raise ValueError(f"Truncated ciphertext in chunk {idx}")

                chunk_aad = (aad or b"") + struct.pack(">I", idx)
                plaintext = aesgcm.decrypt(nonce, ct, chunk_aad)
                parts.append(plaintext)

        return b"".join(parts)

    @staticmethod
    def decrypt_file_streaming(
        source: Path, key: bytes, aad: bytes | None = None,
    ):
        """Generator that yields decrypted chunks. Memory-efficient."""
        aesgcm = AESGCM(key)

        with open(source, "rb") as fin:
            header = fin.read(4)
            if len(header) < 4:
                raise ValueError("Truncated encrypted file header")
            chunk_count = struct.unpack(">I", header)[0]

            for idx in range(chunk_count):
                nonce = fin.read(_NONCE_SIZE)
                ct_len_raw = fin.read(4)
                if len(nonce) < _NONCE_SIZE or len(ct_len_raw) < 4:
                    raise ValueError(f"Truncated chunk {idx}")
                ct_len = struct.unpack(">I", ct_len_raw)[0]
                ct = fin.read(ct_len)
                if len(ct) < ct_len:
                    raise ValueError(f"Truncated ciphertext in chunk {idx}")

                chunk_aad = (aad or b"") + struct.pack(">I", idx)
                yield aesgcm.decrypt(nonce, ct, chunk_aad)

    @staticmethod
    def encrypt_bytes(
        plaintext: bytes, key: bytes, aad: bytes | None = None,
    ) -> bytes:
        """Encrypt small payload (text results, metadata) in one shot."""
        nonce = os.urandom(_NONCE_SIZE)
        aesgcm = AESGCM(key)
        ct = aesgcm.encrypt(nonce, plaintext, aad)
        return nonce + ct

    @staticmethod
    def decrypt_bytes(
        encrypted: bytes, key: bytes, aad: bytes | None = None,
    ) -> bytes:
        """Decrypt one-shot encrypted payload."""
        nonce = encrypted[:_NONCE_SIZE]
        ct = encrypted[_NONCE_SIZE:]
        aesgcm = AESGCM(key)
        return aesgcm.decrypt(nonce, ct, aad)
