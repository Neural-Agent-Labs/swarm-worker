"""Client-side SRP-6a implementation matching NAL Users server.

Group: RFC 5054 2048-bit safe prime, g=2, H=SHA-256.
Wire protocol: Nimbus SRP defaults (M1 = H(A|B|S), M2 = H(A|M1|S)).
All BigIntegers on the wire are lowercase hex, no 0x prefix.

This is intentionally a mirror of src/utils/srp_auth.py in nal-users —
both sides must use the exact same formulas or proofs never match.
"""
from __future__ import annotations

import hashlib
import secrets

# ---------------------------------------------------------------------------
# RFC 5054 2048-bit group
# ---------------------------------------------------------------------------

_N_HEX = (
    "AC6BDB41324A9A9BF166DE5E1389582FAF72B6651987EE07FC3192943DB56050A37329CB"
    "B4A099ED8193E0757767A13DD52312AB4B03310DCD7F48A9DA04FD50E8083969EDB767B0"
    "CF6095179A163AB3661A05FBD5FAAAE82918A9962F0B93B855F97993EC975EEAA80D740A"
    "DBF4FF747359D041D5C33EA71D281E446B14773BCA97B43A23FB801676BD207A436C6481"
    "F1D2B9078717461A5B9D32E688F87748544523B524B0D57D5EA77A2775D2ECFA032CFBDB"
    "F52FB3786160279004E57AE6AF874E7303CE53299CCC041C7BC308D82A5698F3A8D0C382"
    "71AE35F8E9DBFBB694B5C803D89F7AE435DE236D525F54759B65E372FCD68EF20FA7111F"
    "9E4AFF73"
)
_N = int(_N_HEX, 16)
_g = 2
_N_LEN = (_N.bit_length() + 7) // 8  # 256 bytes


def _H(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def _pad(x: int) -> bytes:
    """Zero-pad big-endian to N's byte length."""
    return x.to_bytes(_N_LEN, "big")


def _i2b(x: int) -> bytes:
    """Unpadded big-endian (matches Java BigInteger.toByteArray minus sign)."""
    if x == 0:
        return b"\x00"
    return x.to_bytes((x.bit_length() + 7) // 8, "big")


def _k() -> int:
    return int.from_bytes(_H(_i2b(_N), _pad(_g)), "big")


_K = _k()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_registration_credentials(username: str, password: str) -> tuple[str, str]:
    """Generate (salt_hex, verifier_hex) for SRP registration.

    The server stores both values; it never sees the plaintext password.
    """
    salt = secrets.token_bytes(16)
    inner = _H(f"{username}:{password}".encode())
    x = int.from_bytes(_H(salt, inner), "big")
    v = pow(_g, x, _N)
    return salt.hex(), _i2b(v).hex()


def compute_client_proof(
    username: str,
    password: str,
    salt_hex: str,
    B_hex: str,
) -> tuple[str, str]:
    """Given server challenge (salt, B), return (A_hex, M1_hex).

    Server verifies M1; if correct it returns M2 and an access token.
    """
    salt = bytes.fromhex(salt_hex)
    B = int(B_hex, 16)
    if B % _N == 0:
        raise ValueError("Server sent B ≡ 0 mod N — abort")

    a = secrets.randbits(256 * 8)
    A = pow(_g, a, _N)

    u = int.from_bytes(_H(_pad(A), _pad(B)), "big")
    if u == 0:
        raise ValueError("u == 0 — abort")

    inner = _H(f"{username}:{password}".encode())
    x = int.from_bytes(_H(salt, inner), "big")

    # S = (B - k*g^x)^(a + u*x) mod N
    # Python's % is always non-negative so (B - ...) % N is safe.
    base = (B - _K * pow(_g, x, _N)) % _N
    S = pow(base, a + u * x, _N)

    M1 = _H(_i2b(A), _i2b(B), _i2b(S))
    return _i2b(A).hex(), M1.hex()
