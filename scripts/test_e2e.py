#!/usr/bin/env python3
"""
E2E smoke test: billing → worker → client result delivery.

Tests the complete HIVE / SWARM chain on production without a GPU.
Plays both roles: CLIENT (submits job) + mock SWARM WORKER (completes it).

Usage (existing account):
    set NAL_EMAIL=you@nal.digital
    set NAL_PASSWORD=yourpassword
    python scripts/test_e2e.py

Usage (auto-create temp account):
    python scripts/test_e2e.py --create-account

Phases
------
  0  REGISTER    → /auth/srp/register  (only with --create-account)
  1  LOGIN       → /auth/srp/init + /auth/srp/verify + /me/apikey
  2  SUBMIT      → POST /v1/net/api/jobs  (music job, client side)
  3  REGISTER W  → POST /v1/net/api/workers/register (worker side)
  4  POLL        → GET  /v1/net/api/workers/poll (worker picks up job)
  5  PROGRESS    → POST /v1/net/api/jobs/{id}/progress  (50%)
  6  UPLOAD      → GET  upload-url → PUT fake WAV to R2 presigned URL
  7  COMPLETE    → POST /v1/net/api/jobs/{id}/complete + output_metrics
  8  VERIFY      → GET  /v1/net/api/jobs/{id}  status==completed
  9  BILLING     → earned > 0 in complete response
"""
from __future__ import annotations

import hashlib
import io
import os
import secrets
import struct
import sys
import time
import wave

try:
    import httpx
    _USE_HTTPX = True
except ImportError:
    import urllib.error
    import urllib.request
    _USE_HTTPX = False

# ---------------------------------------------------------------------------
# SRP-6a client (mirrors nal-users src/utils/srp_auth.py)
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


def _sh(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def _pad(x: int) -> bytes:
    return x.to_bytes(_N_LEN, "big")


def _i2b(x: int) -> bytes:
    if x == 0:
        return b"\x00"
    return x.to_bytes((x.bit_length() + 7) // 8, "big")


def _k_const() -> int:
    return int.from_bytes(_sh(_i2b(_N), _pad(_g)), "big")


_K = _k_const()


def srp_registration_credentials(username: str, password: str) -> tuple[str, str]:
    """Return (salt_hex, verifier_hex) for registration."""
    salt = secrets.token_bytes(16)
    inner = _sh(f"{username}:{password}".encode())
    x = int.from_bytes(_sh(salt, inner), "big")
    v = pow(_g, x, _N)
    return salt.hex(), _i2b(v).hex()


def srp_client_proof(username: str, password: str,
                     salt_hex: str, B_hex: str) -> tuple[str, str]:
    """Return (A_hex, M1_hex) given server challenge."""
    salt = bytes.fromhex(salt_hex)
    B = int(B_hex, 16)
    a = secrets.randbits(256 * 8)
    A = pow(_g, a, _N)
    u = int.from_bytes(_sh(_pad(A), _pad(B)), "big")
    inner = _sh(f"{username}:{password}".encode())
    x = int.from_bytes(_sh(salt, inner), "big")
    base = (B - _K * pow(_g, x, _N)) % _N
    S = pow(base, a + u * x, _N)
    M1 = _sh(_i2b(A), _i2b(B), _i2b(S))
    return _i2b(A).hex(), M1.hex()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NAL_USERS_URL = os.environ.get("NAL_USERS_URL", "https://api.nal.digital/v1/users")
HUB_URL       = os.environ.get("NAL_NET_HUB_URL", "https://api.nal.digital/v1/net")
EMAIL         = os.environ.get("NAL_EMAIL", "")
PASSWORD      = os.environ.get("NAL_PASSWORD", "")

WORKER_NAME   = f"e2e-mock-worker-{int(time.time())}"
TEST_MODEL    = "ace-step"
TEST_CLASS    = "music"
POLL_TIMEOUT  = 15

CREATE_ACCOUNT = "--create-account" in sys.argv


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _pass(msg: str) -> None:
    print(f"  \033[32m[OK]\033[0m {msg}")

def _fail(msg: str) -> None:
    print(f"  \033[31m[X]\033[0m {msg}")
    sys.exit(1)

def _info(msg: str) -> None:
    print(f"    {msg}")

def _section(title: str) -> None:
    print(f"\n\033[1;36m{'-'*55}\033[0m")
    print(f"\033[1;36m  {title}\033[0m")
    print(f"\033[1;36m{'-'*55}\033[0m")


def _do_post(url: str, body: dict, headers: dict | None = None, params: dict | None = None) -> tuple[int, dict | str]:
    import json as jsmod
    if params:
        from urllib.parse import urlencode
        url = f"{url}?{urlencode(params)}"
    raw = jsmod.dumps(body).encode()
    h = {**(headers or {}), "Content-Type": "application/json"}
    if _USE_HTTPX:
        r = httpx.post(url, content=raw, headers=h, timeout=60)
        try:
            return r.status_code, r.json()
        except Exception:
            return r.status_code, r.text
    req = urllib.request.Request(url, data=raw, method="POST", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, jsmod.loads(r.read())
    except urllib.error.HTTPError as e:
        body_str = e.read().decode(errors="replace")
        try:
            return e.code, jsmod.loads(body_str)
        except Exception:
            return e.code, body_str


def _do_get(url: str, headers: dict | None = None, params: dict | None = None) -> tuple[int, dict | str | None]:
    import json as jsmod
    if params:
        from urllib.parse import urlencode
        url = f"{url}?{urlencode(params)}"
    if _USE_HTTPX:
        r = httpx.get(url, headers=headers or {}, timeout=60)
        if r.status_code == 204:
            return 204, None
        try:
            return r.status_code, r.json()
        except Exception:
            return r.status_code, r.text
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=POLL_TIMEOUT + 5) as r:
            return r.status, jsmod.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 204:
            return 204, None
        body_str = e.read().decode(errors="replace")
        try:
            return e.code, jsmod.loads(body_str)
        except Exception:
            return e.code, body_str


def post(url: str, **kw) -> dict:
    code, data = _do_post(url, **kw)
    if code not in (200, 201):
        _fail(f"POST {url.split('/')[-1]} returned {code}: {str(data)[:300]}")
    return data  # type: ignore[return-value]


def get(url: str, **kw) -> dict | None:
    code, data = _do_get(url, **kw)
    if code == 204:
        return None
    if code not in (200, 201):
        _fail(f"GET {url.split('/')[-1]} returned {code}: {str(data)[:300]}")
    return data  # type: ignore[return-value]


def put_bytes(url: str, data: bytes, content_type: str = "audio/wav") -> None:
    if _USE_HTTPX:
        r = httpx.put(url, content=data, headers={"Content-Type": content_type}, timeout=30)
        if r.status_code not in (200, 204):
            _fail(f"PUT upload returned {r.status_code}: {r.text[:200]}")
        return
    req = urllib.request.Request(url, data=data, method="PUT",
                                  headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=30):
        pass


def make_wav_1s() -> bytes:
    buf = io.BytesIO()
    n = 8000
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(n)
        wf.writeframes(struct.pack(f"<{n}h", *([0] * n)))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run() -> None:
    global EMAIL, PASSWORD

    print()
    print("\033[1;37m  HIVE SWARM  E2E Smoke Test\033[0m")
    print(f"  Hub:   {HUB_URL}")
    print(f"  Users: {NAL_USERS_URL}")

    # ------------------------------------------------------------------
    # Phase 0 — Optionally register a fresh test account
    # ------------------------------------------------------------------
    if CREATE_ACCOUNT:
        _section("Phase 0  -  Register test account via SRP")

        ts = int(time.time())
        EMAIL    = f"e2etest{ts}@nal.digital"
        PASSWORD = f"SwarmTest{ts}!"
        username = f"e2etest{ts}"

        salt_hex, verifier_hex = srp_registration_credentials(username, PASSWORD)
        code, resp = _do_post(f"{NAL_USERS_URL}/auth/srp/register", body={
            "username": username,
            "email": EMAIL,
            "salt": salt_hex,
            "verifier": verifier_hex,
            "first_name": "Swarm",
            "last_name": "Tester",
            "accepted_terms_version": "1.0.0",
            "accepted_privacy_version": "1.0.0",
        })
        if code in (200, 201):
            _pass(f"Account created: {EMAIL}")
            _info(f"Password: {PASSWORD}")
        elif code == 409:
            _info("Account already exists — continuing with login")
        else:
            _fail(f"Registration failed ({code}): {resp}")

    if not EMAIL or not PASSWORD:
        _fail("Set NAL_EMAIL and NAL_PASSWORD env vars, or use --create-account")

    # ------------------------------------------------------------------
    # Phase 1 — SRP Login
    # ------------------------------------------------------------------
    _section("Phase 1  -  SRP Login")

    # Init
    code, challenge = _do_post(f"{NAL_USERS_URL}/auth/srp/init",
                                body={"identifier": EMAIL})
    if code != 200:
        _fail(f"SRP init failed ({code}): {challenge}")
    challenge = challenge  # type: ignore[assignment]
    assert isinstance(challenge, dict)

    salt_hex  = challenge["salt"]
    B_hex     = challenge["B"]
    session_id = challenge["session_id"]
    username  = challenge["username"]
    _pass(f"SRP challenge received for '{username}'")

    # Verify
    A_hex, M1_hex = srp_client_proof(username, PASSWORD, salt_hex, B_hex)
    code, verify = _do_post(f"{NAL_USERS_URL}/auth/srp/verify",
                             body={"session_id": session_id, "A": A_hex, "M1": M1_hex})
    if code != 200:
        _fail(f"SRP verify failed ({code}): {verify}")
    assert isinstance(verify, dict)
    jwt = verify["access_token"]
    _pass(f"SRP login OK  (…{jwt[-12:]})")

    # Create worker API key (30-day)
    # expires_in must be an ISO UTC datetime (not seconds delta)
    import datetime as _dt
    # Must be tomorrow or later: validator normalizes to midnight-UTC, so today midnight is already past
    exp_dt = (_dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(days=2)).replace(hour=12, minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    code, key_resp = _do_post(f"{NAL_USERS_URL}/me/apikey",
                               body={"name": "e2e-smoke-test", "scopes": ["user:read"], "expires_in": exp_dt},
                               headers={"Authorization": f"Bearer {jwt}"})
    if code not in (200, 201):
        _fail(f"API key creation failed ({code}): {key_resp}")
    assert isinstance(key_resp, dict)
    api_key = key_resp["access_token"]
    _pass(f"API key: …{api_key[-12:]}")

    code, me = _do_get(f"{NAL_USERS_URL}/me",
                        headers={"Authorization": f"Bearer {jwt}"})
    if code != 200:
        _fail(f"/me failed ({code}): {me}")
    assert isinstance(me, dict)
    user_id = me["id"]
    _pass(f"User ID: {user_id}  ({me['email']})")

    auth = {"Authorization": f"Bearer {api_key}"}

    # ------------------------------------------------------------------
    # Phase 2 — Client submits music job
    # ------------------------------------------------------------------
    _section("Phase 2  -  Client submits music job")

    import uuid as _uuid
    our_correlation_id = str(_uuid.uuid4())
    job = post(f"{HUB_URL}/api/jobs",
               body={
                   "model": TEST_MODEL,
                   "model_class": TEST_CLASS,
                   "params": {"prompt": "e2e smoke test silence 1s", "duration": 1},
                   "correlation_id": our_correlation_id,
               },
               headers=auth)

    job_id   = job["id"]
    assert job_id == our_correlation_id, f"Hub ignored correlation_id: {job_id} != {our_correlation_id}"
    est_cost = job.get("estimated_cost", 0)
    _pass(f"Job queued: {job_id}")
    _info(f"Status: {job['status']}  |  Estimated cost: {est_cost:.4f} credits")

    # ------------------------------------------------------------------
    # Phase 3 — Mock worker registers
    # ------------------------------------------------------------------
    _section("Phase 3  -  Mock worker registers with Hub")

    reg = post(f"{HUB_URL}/api/workers/register",
               body={
                   "worker_name": WORKER_NAME,
                   "gpu_model": "E2E-Mock-GPU",
                   "vram_mb": 8192,
                   "available_models": [TEST_MODEL, "wan2.2-t2v"],
                   "loaded_model": TEST_MODEL,
                   "pricing_class": TEST_CLASS,
               },
               headers=auth)
    _pass(f"Registered as '{WORKER_NAME}'  (reputation: {reg.get('reputation_score', 0):.2f})")

    # ------------------------------------------------------------------
    # Phase 4 — Worker polls and picks up the job
    # ------------------------------------------------------------------
    _section("Phase 4  -  Worker polls for job")

    polled = None
    # We need OUR specific job (identified by correlation_id). The queue may
    # contain leftover jobs from prior test runs that were never written to
    # Postgres. If the worker picks one up, fail it immediately so it leaves
    # the worker's claim and we can poll again for ours.
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        code, data = _do_get(
            f"{HUB_URL}/api/workers/poll",
            params={"worker_id": WORKER_NAME, "capabilities": TEST_MODEL, "timeout": 5},
            headers=auth,
        )
        if code == 200 and isinstance(data, dict):
            got_id = data.get("job_id", "")
            if got_id == job_id:
                polled = data
                break
            # Got a stale leftover job — fail it and poll again
            _info(f"Discarding orphaned job {got_id[:8]}... (not our job)")
            _do_post(
                f"{HUB_URL}/api/jobs/{got_id}/fail",
                body={"error": "e2e test cleanup: orphaned queue entry"},
                params={"worker_id": WORKER_NAME},
                headers=auth,
            )
            continue
        time.sleep(1)

    if not polled:
        _fail("Worker never received our submitted job — check Hub logs / Redis")
    assert isinstance(polled, dict)
    _pass(f"Picked up job {job_id[:8]}...  model={polled['model']}")

    # ------------------------------------------------------------------
    # Phase 5 — Worker reports 50% progress
    # ------------------------------------------------------------------
    _section("Phase 5  -  Worker reports progress (50%)")

    prog = post(f"{HUB_URL}/api/jobs/{job_id}/progress",
                body={"job_id": job_id, "progress": 0.5, "step": 1, "total_steps": 2},
                params={"worker_id": WORKER_NAME},
                headers=auth)
    if prog.get("ok"):
        _pass("Progress 50% accepted")
    else:
        _fail(f"Progress rejected: {prog}")

    time.sleep(0.5)

    # ------------------------------------------------------------------
    # Phase 6 — Get presigned R2 upload URL, upload fake WAV
    # ------------------------------------------------------------------
    _section("Phase 6  -  Upload result to R2")

    upload_info = get(
        f"{HUB_URL}/api/jobs/{job_id}/upload-url",
        params={"filename": "result.wav", "content_type": "audio/wav"},
        headers=auth,
    )
    if not upload_info or "upload_url" not in upload_info:
        _fail(f"No upload URL returned: {upload_info}")
    assert isinstance(upload_info, dict)

    _info(f"Upload URL: {upload_info['upload_url'][:70]}…")
    _info(f"Result URL: {upload_info['result_url']}")

    wav_data = make_wav_1s()
    _info(f"Uploading {len(wav_data)}-byte WAV (1s silence)…")
    put_bytes(upload_info["upload_url"], wav_data, "audio/wav")
    _pass("Uploaded to R2")

    # ------------------------------------------------------------------
    # Phase 7 — Worker reports complete + billing output_metrics
    # ------------------------------------------------------------------
    _section("Phase 7  -  Worker reports complete  (billing trigger)")

    complete = post(
        f"{HUB_URL}/api/jobs/{job_id}/complete",
        body={
            "result_url": upload_info["result_url"],
            "metadata": {
                "output_metrics": {"output_second": 1.0},  # triggers billing at nal-users
                "duration_secs": 1.0,
            },
        },
        params={"worker_id": WORKER_NAME},
        headers=auth,
    )
    if not complete.get("ok"):
        _fail(f"Complete rejected: {complete}")
    earned = complete.get("earned", -1)
    _pass(f"Job complete  |  worker earned: {earned:.4f} credits")

    # ------------------------------------------------------------------
    # Phase 8 — Client verifies job status
    # ------------------------------------------------------------------
    _section("Phase 8  -  Client fetches final job status")

    status = get(f"{HUB_URL}/api/jobs/{job_id}", headers=auth)
    assert isinstance(status, dict)
    _info(f"Status   : {status.get('status')}")
    _info(f"Progress : {status.get('progress', 0)*100:.0f}%")
    _info(f"Result   : {status.get('result_url', '–')}")
    _info(f"Worker   : {status.get('worker_id', '–')}")

    if status.get("status") != "completed":
        _fail(f"Expected status=completed, got {status.get('status')!r}")
    if not status.get("result_url"):
        _fail("result_url is empty in completed job")
    _pass("Job is completed with result_url [OK]")

    # ------------------------------------------------------------------
    # Phase 9 — Billing check
    # ------------------------------------------------------------------
    _section("Phase 9  -  Billing verification")

    if earned > 0:
        _pass(f"Billing OK — worker earned {earned:.4f} credits  (est. cost {est_cost:.4f} × 0.85)")
    elif est_cost == 0:
        _pass("Cost is 0.0 — billing not triggered (zero-cost model/workspace, expected)")
    else:
        _fail(f"Billing problem: earned={earned}, est_cost={est_cost}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print()
    print(f"\033[1;32m{'='*55}\033[0m")
    print("\033[1;32m  ALL 9 PHASES PASSED\033[0m")
    print(f"\033[1;32m{'='*55}\033[0m")
    print()
    print(f"  Job ID     : {job_id}")
    print(f"  Result URL : {status.get('result_url')}")
    print(f"  Est. cost  : {est_cost:.4f} credits")
    print(f"  Earned     : {earned:.4f} credits")
    print()


if __name__ == "__main__":
    run()
