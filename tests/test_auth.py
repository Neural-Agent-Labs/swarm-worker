"""Tests for worker auth flow."""
import httpx
import pytest
import respx

from worker_agent.auth import AuthError, login, provision_worker

NAL_USERS_URL = "http://localhost:8086"
HUB_URL = "http://localhost:8160"


def _srp_challenge(username: str = "testuser") -> dict:
    """A syntactically valid SRP round-1 response.

    The proof the client computes from it will never match a real verifier,
    which is fine: the `/auth/srp/verify` mock decides the outcome. What
    matters is that `compute_client_proof` gets well-formed hex.
    """
    from worker_agent.srp_client import _N, _i2b

    return {
        "salt": "0123456789abcdef0123456789abcdef",
        "B": _i2b(_N - 1).hex(),
        "session_id": "sess-1",
        "username": username,
    }


@respx.mock
def test_login_success():
    respx.post(f"{NAL_USERS_URL}/auth/srp/init").mock(
        return_value=httpx.Response(200, json=_srp_challenge())
    )
    respx.post(f"{NAL_USERS_URL}/auth/srp/verify").mock(
        return_value=httpx.Response(200, json={
            "access_token": "jwt-token-123",
            "refresh_token": "refresh-456",
            "server_proof": "aa",
            "user_id": 42,
            "uuid": "00000000-0000-0000-0000-000000000042",
            "token_type": "JWT",
            "expires_in": 900,
        })
    )
    respx.post(f"{NAL_USERS_URL}/me/apikey").mock(
        return_value=httpx.Response(201, json={
            "access_token": "apikey-long-lived",
            "token_type": "ApiKey",
            "expires_in": 2592000,
        })
    )
    respx.get(f"{NAL_USERS_URL}/me").mock(
        return_value=httpx.Response(200, json={
            "id": 42,
            "email": "test@example.com",
            "username": "testuser",
        })
    )

    result = login("test@example.com", "password123", nal_users_url=NAL_USERS_URL)
    assert result["api_key"] == "apikey-long-lived"
    assert result["user_id"] == 42
    assert result["email"] == "test@example.com"


@respx.mock
def test_login_bad_credentials():
    respx.post(f"{NAL_USERS_URL}/auth/srp/init").mock(
        return_value=httpx.Response(200, json=_srp_challenge())
    )
    respx.post(f"{NAL_USERS_URL}/auth/srp/verify").mock(
        return_value=httpx.Response(401, json={"detail": "Invalid credentials or session expired"})
    )

    with pytest.raises(AuthError, match="Invalid credentials"):
        login("bad@example.com", "wrong", nal_users_url=NAL_USERS_URL)


@respx.mock
def test_login_second_machine_gets_its_own_key_name():
    """A key name already taken must not lock the account out of a second GPU.

    nal-users enforces (user_id, name) uniqueness on API keys, so the fixed
    name "nal-worker" let exactly ONE machine per account sign in: every other
    box got a 400 "Token with this name already exists" surfaced to the user as
    a failed login. The name is now per-machine, and a collision retries with a
    suffix rather than giving up.
    """
    respx.post(f"{NAL_USERS_URL}/auth/srp/init").mock(
        return_value=httpx.Response(200, json=_srp_challenge())
    )
    respx.post(f"{NAL_USERS_URL}/auth/srp/verify").mock(
        return_value=httpx.Response(200, json={
            "access_token": "jwt-token-123",
            "refresh_token": "refresh-456",
            "server_proof": "aa",
            "user_id": 42,
            "uuid": "00000000-0000-0000-0000-000000000042",
            "token_type": "JWT",
            "expires_in": 900,
        })
    )
    respx.get(f"{NAL_USERS_URL}/me").mock(
        return_value=httpx.Response(200, json={
            "id": 42, "email": "test@example.com", "username": "testuser",
        })
    )

    seen_names: list[str] = []

    def _mint(request: httpx.Request) -> httpx.Response:
        import json as _json

        name = _json.loads(request.content)["name"]
        seen_names.append(name)
        if len(seen_names) == 1:
            return httpx.Response(400, json={
                "detail": [{"type": "ValidationError",
                            "msg": "Token with this name already exists"}]
            })
        return httpx.Response(201, json={
            "access_token": "apikey-second-machine",
            "token_type": "ApiKey",
            "expires_in": 2592000,
        })

    respx.post(f"{NAL_USERS_URL}/me/apikey").mock(side_effect=_mint)

    result = login("test@example.com", "password123", nal_users_url=NAL_USERS_URL)

    assert result["api_key"] == "apikey-second-machine"
    assert len(seen_names) == 2, "a taken name must be retried, not surfaced as a login failure"
    assert seen_names[0] != seen_names[1]
    # Both names identify the machine rather than being the old fixed literal.
    assert all(n.startswith("nal-worker-") for n in seen_names)


@respx.mock
def test_login_reports_a_real_mint_failure():
    """Only a name collision is retried — anything else must surface."""
    respx.post(f"{NAL_USERS_URL}/auth/srp/init").mock(
        return_value=httpx.Response(200, json=_srp_challenge())
    )
    respx.post(f"{NAL_USERS_URL}/auth/srp/verify").mock(
        return_value=httpx.Response(200, json={
            "access_token": "jwt-token-123", "refresh_token": "r", "server_proof": "aa",
            "user_id": 42, "uuid": "u", "token_type": "JWT", "expires_in": 900,
        })
    )
    calls = {"n": 0}

    def _mint(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(403, json={"detail": "insufficient scope"})

    respx.post(f"{NAL_USERS_URL}/me/apikey").mock(side_effect=_mint)

    with pytest.raises(AuthError, match="Failed to create API key"):
        login("test@example.com", "password123", nal_users_url=NAL_USERS_URL)
    assert calls["n"] == 1, "a non-collision error must not be retried"


@respx.mock
def test_provision_worker_success():
    respx.post(f"{HUB_URL}/api/workers/provision").mock(
        return_value=httpx.Response(200, json={
            "owner_id": 42,
            "workspace_labels": {"ws_free": True, "ws_public": True},
            "reputation_score": 0.1,
        })
    )

    result = provision_worker(
        api_key="apikey-long-lived",
        gpu_model="RTX 4090",
        vram_mb=24576,
        available_models=["t2v", "i2v"],
        hub_url=HUB_URL,
    )
    assert result["owner_id"] == 42
    assert result["workspace_labels"]["ws_free"] is True
    assert result["reputation_score"] == 0.1


@respx.mock
def test_provision_worker_unauthorized():
    respx.post(f"{HUB_URL}/api/workers/provision").mock(
        return_value=httpx.Response(401, json={"detail": "Invalid token"})
    )

    with pytest.raises(AuthError, match="provision failed"):
        provision_worker(
            api_key="bad-key",
            gpu_model="RTX 4090",
            vram_mb=24576,
            available_models=[],
            hub_url=HUB_URL,
        )
