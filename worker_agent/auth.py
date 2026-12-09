"""NAL NET Worker authentication — login via NAL Users (SRP-6a), provision via Hub."""

from __future__ import annotations

import logging
import os
import re

import httpx

from worker_agent.srp_client import compute_client_proof

logger = logging.getLogger("worker-agent.auth")

# Production: https://api.nal.digital/v1/users  (Kong route is /v1/users, plural)
# Local dev override: NAL_USERS_URL=http://localhost:8086
NAL_USERS_URL_DEFAULT = os.getenv("NAL_USERS_URL", "https://api.nal.digital/v1/users")


class AuthError(Exception):
    """Authentication or provisioning failure."""


def _machine_slug() -> str:
    """Stable, wire-legal identifier for this machine.

    nal-users constrains key names to letters, digits, underscore, hyphen and
    whitespace (3-64 chars), so the hostname is stripped to that alphabet.
    """
    import socket

    raw = socket.gethostname() or "worker"
    slug = re.sub(r"[^a-zA-Z0-9_-]", "-", raw).strip("-")
    return (slug or "worker")[:40]


def _key_name_candidates() -> list[str]:
    """Names to try for this machine's API key, in order."""
    import secrets

    base = f"nal-worker-{_machine_slug()}"
    return [base] + [f"{base}-{secrets.token_hex(3)}" for _ in range(3)]


def _is_duplicate_name(resp: httpx.Response) -> bool:
    """True when nal-users refused the mint only because the name is taken."""
    if resp.status_code != 400:
        return False
    return "already exists" in resp.text


def login(
    email: str,
    password: str,
    nal_users_url: str = NAL_USERS_URL_DEFAULT,
) -> dict:
    """Login to NAL Users via SRP-6a, create long-lived API key, return auth info.

    Returns: {"api_key": str, "user_id": int, "email": str}
    """
    # Step 1a: SRP init — get server challenge (salt, B)
    resp = httpx.post(
        f"{nal_users_url}/auth/srp/init",
        json={"identifier": email},
        timeout=15,
    )
    if resp.status_code != 200:
        raise AuthError(f"SRP init failed ({resp.status_code}): {resp.text[:200]}")

    challenge = resp.json()
    salt_hex = challenge["salt"]
    B_hex = challenge["B"]
    session_id = challenge["session_id"]
    username = challenge["username"]

    # Step 1b: SRP verify — compute client proof
    A_hex, M1_hex = compute_client_proof(username, password, salt_hex, B_hex)
    resp = httpx.post(
        f"{nal_users_url}/auth/srp/verify",
        json={"session_id": session_id, "A": A_hex, "M1": M1_hex},
        timeout=15,
    )
    if resp.status_code != 200:
        detail = "SRP verification failed (wrong password?)"
        try:
            detail = str(resp.json().get("detail", detail))
        except Exception:
            detail = resp.text[:200]
        raise AuthError(f"Invalid credentials: {detail}")

    jwt_token = resp.json()["access_token"]

    # Step 2: Create long-lived API key for worker (30 days, ISO UTC datetime).
    # The server validator normalizes the datetime to midnight UTC, so we must
    # pass a date at least 1 day ahead (today midnight is already in the past).
    from datetime import datetime, timedelta, timezone

    exp_dt = (
        (datetime.now(timezone.utc) + timedelta(days=31))
        .replace(hour=12, minute=0, second=0, microsecond=0)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    # The key name must be unique per (user, name) -- nal-users rejects a
    # duplicate with 400 "Token with this name already exists". A fixed
    # "nal-worker" therefore let ONE machine per account log in and failed on
    # every other GPU the same user owns, which is exactly the multi-machine
    # case this network exists for. Name the key after the machine, and if
    # that name is taken (re-install after losing .worker/config.json, or two
    # boxes with the same hostname) fall back to a random suffix.
    resp = None
    for candidate in _key_name_candidates():
        resp = httpx.post(
            f"{nal_users_url}/me/apikey",
            json={
                "name": candidate,
                "scopes": ["user:read"],
                "expires_in": exp_dt,
            },
            headers={"Authorization": f"Bearer {jwt_token}"},
            timeout=15,
        )
        # nal-users returns 201 Created (not 200) on a successful mint.
        if resp.status_code in (200, 201):
            break
        if not _is_duplicate_name(resp):
            raise AuthError(f"Failed to create API key: {resp.text[:200]}")
        logger.info("API key name %r already taken — retrying", candidate)
    else:
        raise AuthError(
            "Could not mint an API key: every candidate name was already "
            "taken. Delete the stale 'nal-worker-*' keys in your NAL account "
            "settings and sign in again."
        )

    api_key = resp.json()["access_token"]

    # Step 3: Get user info
    resp = httpx.get(
        f"{nal_users_url}/me",
        headers={"Authorization": f"Bearer {jwt_token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        raise AuthError(f"Failed to get user info: {resp.text[:200]}")

    user_data = resp.json()

    return {
        "api_key": api_key,
        "user_id": user_data.get("id", 0),
        "email": user_data.get("email", email),
    }


def provision_worker(
    api_key: str,
    gpu_model: str,
    vram_mb: int,
    available_models: list[str],
    hub_url: str | None = None,
) -> dict:
    """Register worker with Hub and get infrastructure config.

    Returns dict with: hatchet_token, hatchet_host, r2_endpoint, r2_access_key,
    r2_secret_key, r2_bucket, workspace_labels, reputation_score
    """
    if hub_url is None:
        from worker_agent.config import HUB_URL

        hub_url = HUB_URL
    resp = httpx.post(
        f"{hub_url}/api/workers/provision",
        json={
            "gpu_model": gpu_model,
            "vram_mb": vram_mb,
            "available_models": available_models,
        },
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15,
    )
    if resp.status_code != 200:
        raise AuthError(f"Worker provision failed: {resp.text[:200]}")

    return resp.json()


def login_device(
    nal_users_url: str = NAL_USERS_URL_DEFAULT,
    client_id: str = "",
    scopes: list[str] | None = None,
    open_browser: bool = True,
) -> dict:
    """OAuth 2.0 Device Authorization Grant (RFC 8628).

    The convenient, password-free onboarding: the worker asks nal-users for a
    short user-code + verification URL, opens the user's browser to the NAL web
    login, and polls until the user approves. NO password ever touches this
    process or any command line.

    Returns {"api_key": access_token, "refresh_token": str, "user_id": int,
             "email": str}.
    """
    import os
    import time
    import webbrowser

    client_id = client_id or os.getenv("NAL_NET_OAUTH_CLIENT_ID", "nal-net-worker")
    scope = " ".join(
        scopes or os.getenv("NAL_NET_OAUTH_SCOPES", "openid profile offline_access").split()
    )

    with httpx.Client(timeout=20) as c:
        r = c.post(f"{nal_users_url}/oauth/device", data={"client_id": client_id, "scope": scope})
        if r.status_code != 200:
            raise AuthError(f"Device authorization failed ({r.status_code}): {r.text[:200]}")
        d = r.json()
        device_code = d["device_code"]
        user_code = d["user_code"]
        verify = d.get("verification_uri_complete") or d.get("verification_uri")
        interval = max(1, int(d.get("interval", 5)))
        expires_in = int(d.get("expires_in", 600))

        print("\n  Connect this NAL NET worker — open in your browser:\n")
        print(f"      {verify}\n")
        print(f"  and confirm the code:  {user_code}\n")
        if open_browser:
            try:
                webbrowser.open(verify)
            except Exception:
                pass
        print("  Waiting for you to approve in the browser...")

        deadline = time.time() + expires_in
        access_token = ""
        refresh_token = ""
        while time.time() < deadline:
            time.sleep(interval)
            t = c.post(
                f"{nal_users_url}/oauth/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "device_code": device_code,
                    "client_id": client_id,
                },
            )
            if t.status_code == 200:
                tok = t.json()
                access_token = tok["access_token"]
                refresh_token = tok.get("refresh_token", "")
                break
            try:
                err = (t.json() or {}).get("error", "")
            except Exception:
                err = t.text[:120]
            if err == "authorization_pending":
                continue
            if err == "slow_down":
                interval += 5
                continue
            raise AuthError(f"Device login failed: {err or t.text[:160]}")
        if not access_token:
            raise AuthError("Device login timed out (code expired) — re-run login.")

        me = c.get(f"{nal_users_url}/me", headers={"Authorization": f"Bearer {access_token}"})
        user = me.json() if me.status_code == 200 else {}

    return {
        "api_key": access_token,
        "refresh_token": refresh_token,
        "user_id": int(user.get("id", 0) or 0),
        "email": user.get("email", ""),
    }
