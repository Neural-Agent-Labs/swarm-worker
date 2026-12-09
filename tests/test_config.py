"""Tests for persistent worker config."""
import tempfile
from pathlib import Path


def test_save_and_load_config():
    from worker_agent.config import WorkerConfig, load_config, save_config

    with tempfile.TemporaryDirectory() as td:
        cfg_path = Path(td) / "config.json"
        cfg = WorkerConfig(
            api_key="test-key",
            user_id=42,
            email="test@example.com",
            hub_url="http://localhost:8160",
        )
        save_config(cfg, cfg_path)
        loaded = load_config(cfg_path)
        assert loaded is not None
        assert loaded.api_key == "test-key"
        assert loaded.user_id == 42
        assert loaded.email == "test@example.com"
        assert loaded.hub_url == "http://localhost:8160"


def test_load_missing_config():
    from worker_agent.config import load_config
    result = load_config(Path("/nonexistent/config.json"))
    assert result is None


def test_env_var_fallback(monkeypatch):
    from worker_agent.config import get_config_value
    monkeypatch.setenv("NAL_NET_HUB_URL", "http://custom:9999")
    assert get_config_value("HUB_URL", "http://default") == "http://custom:9999"


def test_config_defaults(monkeypatch):
    """Out of the box a worker points at PRODUCTION, not localhost.

    `hub_url` is a `default_factory` reading `NAL_NET_HUB_URL`, so the env has
    to be cleared to see the real default. This test asserted
    `http://localhost:8160` for a long time — a value the code stopped using
    when the default flipped to the public gateway, and nothing caught it
    because this repo has no CI.
    """
    monkeypatch.delenv("NAL_NET_HUB_URL", raising=False)
    from worker_agent.config import WorkerConfig
    cfg = WorkerConfig()
    assert cfg.hub_url == "https://api.nal.digital/v1/net"
    assert cfg.worker_type == "nal_net"
    assert cfg.pricing_class == "video_gen"


def test_env_overrides_beat_the_saved_file(monkeypatch):
    """`NAL_NET_*` wins over `.worker/config.json`.

    This is the direction README.md promises, and the one orchestrated
    deployments need: the image ships whatever it was built with, the
    operator's environment decides.
    """
    from worker_agent.config import WorkerConfig, apply_env_overrides

    cfg = WorkerConfig(
        api_key="from-file", user_id=1, email="file@example.com", hub_url="http://file:1"
    )
    monkeypatch.setenv("NAL_NET_API_KEY", "from-env")
    monkeypatch.setenv("NAL_NET_USER_ID", "42")
    monkeypatch.setenv("NAL_NET_EMAIL", "env@example.com")
    monkeypatch.setenv("NAL_NET_HUB_URL", "http://env:2")
    monkeypatch.setenv("NAL_NET_PRICING_CLASS", "image_gen")

    apply_env_overrides(cfg)
    assert cfg.api_key == "from-env"
    assert cfg.user_id == 42
    assert cfg.email == "env@example.com"
    assert cfg.hub_url == "http://env:2"
    assert cfg.pricing_class == "image_gen"


def test_credentials_can_come_from_env_alone(monkeypatch):
    """A worker must be configurable WITHOUT the interactive login.

    `python -m worker_agent login` opens a browser. A container has no browser,
    so if credentials could only come from that flow, `Dockerfile.worker` could
    never produce a running worker — it would print "Not logged in" and exit 1.
    """
    from worker_agent.config import WorkerConfig, apply_env_overrides

    cfg = WorkerConfig()
    assert not cfg.is_authenticated

    monkeypatch.setenv("NAL_NET_API_KEY", "sk-test")
    monkeypatch.setenv("NAL_NET_USER_ID", "7")
    monkeypatch.setenv("NAL_NET_EMAIL", "worker@example.com")
    apply_env_overrides(cfg)

    assert cfg.is_authenticated
    assert cfg.is_provisioned


def test_unset_env_leaves_the_saved_value_alone(monkeypatch):
    """Exporting a partial set must not blank out the rest of a logged-in config."""
    from worker_agent.config import WorkerConfig, apply_env_overrides

    for var in ("NAL_NET_API_KEY", "NAL_NET_USER_ID", "NAL_NET_EMAIL", "NAL_NET_HUB_URL"):
        monkeypatch.delenv(var, raising=False)
    cfg = WorkerConfig(api_key="keep", user_id=5, email="keep@example.com")
    apply_env_overrides(cfg)
    assert (cfg.api_key, cfg.user_id, cfg.email) == ("keep", 5, "keep@example.com")


def test_non_integer_user_id_env_is_ignored_not_zeroed(monkeypatch):
    """A typo must not silently look like "never logged in".

    `is_authenticated` treats `user_id == 0` as false, so coercing a bad value
    to 0 would surface as an authentication failure with no hint that an env
    var was at fault.
    """
    from worker_agent.config import WorkerConfig, apply_env_overrides

    cfg = WorkerConfig(api_key="k", user_id=9, email="e@x.com")
    monkeypatch.setenv("NAL_NET_USER_ID", "not-a-number")
    apply_env_overrides(cfg)
    assert cfg.user_id == 9
    assert cfg.is_authenticated


def test_is_authenticated_false():
    from worker_agent.config import WorkerConfig
    cfg = WorkerConfig()
    assert not cfg.is_authenticated


def test_is_authenticated_true():
    from worker_agent.config import WorkerConfig
    cfg = WorkerConfig(api_key="key", user_id=1, email="a@b.com")
    assert cfg.is_authenticated
