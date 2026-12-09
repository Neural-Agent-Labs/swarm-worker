import os

import pytest
from cryptography.exceptions import InvalidTag

from app.services.crypto import CHUNK_SIZE, JobCrypto


class TestJobCryptoKeys:
    def test_generate_key_returns_32_bytes(self):
        key = JobCrypto.generate_key()
        assert isinstance(key, bytes)
        assert len(key) == 32

    def test_keys_are_random(self):
        assert JobCrypto.generate_key() != JobCrypto.generate_key()


class TestBytesEncryption:
    def test_roundtrip(self):
        key = JobCrypto.generate_key()
        data = b"test data " * 100
        enc = JobCrypto.encrypt_bytes(data, key)
        assert enc != data
        assert JobCrypto.decrypt_bytes(enc, key) == data

    def test_wrong_key_fails(self):
        enc = JobCrypto.encrypt_bytes(b"secret", JobCrypto.generate_key())
        with pytest.raises(InvalidTag):
            JobCrypto.decrypt_bytes(enc, JobCrypto.generate_key())

    def test_different_ciphertext_each_time(self):
        key = JobCrypto.generate_key()
        e1 = JobCrypto.encrypt_bytes(b"same", key)
        e2 = JobCrypto.encrypt_bytes(b"same", key)
        assert e1 != e2  # different nonce

    def test_empty_data(self):
        key = JobCrypto.generate_key()
        enc = JobCrypto.encrypt_bytes(b"", key)
        assert JobCrypto.decrypt_bytes(enc, key) == b""

    def test_with_aad(self):
        key = JobCrypto.generate_key()
        aad = b"job-123"
        enc = JobCrypto.encrypt_bytes(b"data", key, aad=aad)
        assert JobCrypto.decrypt_bytes(enc, key, aad=aad) == b"data"

    def test_wrong_aad_fails(self):
        key = JobCrypto.generate_key()
        enc = JobCrypto.encrypt_bytes(b"data", key, aad=b"job-1")
        with pytest.raises(InvalidTag):
            JobCrypto.decrypt_bytes(enc, key, aad=b"job-2")


class TestFileEncryption:
    def test_small_file_roundtrip(self, tmp_path):
        src = tmp_path / "video.mp4"
        src.write_bytes(b"small video " * 100)
        dst = tmp_path / "video.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key)
        assert dst.exists()
        assert b"small video" not in dst.read_bytes()

        decrypted = JobCrypto.decrypt_file(dst, key)
        assert decrypted == b"small video " * 100

    def test_large_file_multiple_chunks(self, tmp_path):
        src = tmp_path / "big.mp4"
        # 2.5 chunks worth of data
        data = os.urandom(CHUNK_SIZE * 2 + CHUNK_SIZE // 2)
        src.write_bytes(data)
        dst = tmp_path / "big.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key)
        decrypted = JobCrypto.decrypt_file(dst, key)
        assert decrypted == data

    def test_exact_chunk_boundary(self, tmp_path):
        src = tmp_path / "exact.mp4"
        data = os.urandom(CHUNK_SIZE * 2)  # exactly 2 chunks
        src.write_bytes(data)
        dst = tmp_path / "exact.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key)
        assert JobCrypto.decrypt_file(dst, key) == data

    def test_empty_file(self, tmp_path):
        src = tmp_path / "empty.mp4"
        src.write_bytes(b"")
        dst = tmp_path / "empty.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key)
        assert JobCrypto.decrypt_file(dst, key) == b""

    def test_with_aad(self, tmp_path):
        src = tmp_path / "aad.mp4"
        src.write_bytes(b"aad test data " * 1000)
        dst = tmp_path / "aad.enc"
        key = JobCrypto.generate_key()
        aad = b"job-456"

        JobCrypto.encrypt_file(src, dst, key, aad=aad)
        assert JobCrypto.decrypt_file(dst, key, aad=aad) == b"aad test data " * 1000

    def test_wrong_aad_fails_on_decrypt(self, tmp_path):
        src = tmp_path / "wrong_aad.mp4"
        src.write_bytes(b"data")
        dst = tmp_path / "wrong_aad.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key, aad=b"correct")
        with pytest.raises(InvalidTag):
            JobCrypto.decrypt_file(dst, key, aad=b"wrong")

    def test_wrong_key_fails(self, tmp_path):
        src = tmp_path / "wrongkey.mp4"
        src.write_bytes(b"secret video")
        dst = tmp_path / "wrongkey.enc"

        JobCrypto.encrypt_file(src, dst, JobCrypto.generate_key())
        with pytest.raises(InvalidTag):
            JobCrypto.decrypt_file(dst, JobCrypto.generate_key())


class TestStreamingDecryption:
    def test_streaming_matches_full_decrypt(self, tmp_path):
        src = tmp_path / "stream.mp4"
        data = os.urandom(CHUNK_SIZE * 3 + 1000)
        src.write_bytes(data)
        dst = tmp_path / "stream.enc"
        key = JobCrypto.generate_key()

        JobCrypto.encrypt_file(src, dst, key)

        # Full decrypt
        full = JobCrypto.decrypt_file(dst, key)

        # Streaming decrypt
        chunks = list(JobCrypto.decrypt_file_streaming(dst, key))
        streamed = b"".join(chunks)

        assert streamed == full == data
        assert len(chunks) == 4  # 3 full + 1 partial
