"""Worker agent configuration — persistent config with env var fallback."""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from worker_agent.secretfile import write_secret_json

logger = logging.getLogger("worker-agent.config")

ROOT = Path(__file__).resolve().parent.parent
WORKER_DIR = ROOT / ".worker"
CONFIG_FILE = WORKER_DIR / "config.json"


MACHINE_FILE = WORKER_DIR / "machine-id"


#: Second names for the self-hosted hub slot, by `NAL_NET_*` suffix. The
#: product is SWARM and the hub you run is SWARM Lite; the older names are in
#: shell profiles and unit files and in what hubs print, so they stay and win.
_ENV_ALIASES: dict[str, str] = {
    "FREE_POOL_URL": "SWARM_HUB_URL",
    "FREE_POOL_KEY": "SWARM_HUB_KEY",
}


def _alias_value(suffix: str) -> str:
    """What the second name of `NAL_NET_{suffix}` holds, or "" if it has none."""
    alias = _ENV_ALIASES.get(suffix)
    return os.environ.get(alias, "").strip() if alias else ""


def get_config_value(key: str, default: str = "") -> str:
    """Env var NAL_NET_{KEY}, then its alias if it has one, then the default.

    An old name set to nothing gives way to an alias that says something, and
    is otherwise returned as it is: an empty pool address turns the pool off.
    """
    suffix = key.upper()
    raw = os.environ.get(f"NAL_NET_{suffix}")
    if raw is not None and raw.strip():
        return raw
    return _alias_value(suffix) or (default if raw is None else raw)


def machine_id() -> str:
    """A stable id for this installation. Random, persisted, meaningless.

    Two things need one and would otherwise each invent their own. A group
    node id has to be unique per machine — the old default was
    `exec-<gid[:8]>`, *identical on every executing machine in a group*, which
    is harmless only while executors never announce themselves and becomes a
    collision the moment they do. And staged rollout buckets a machine by
    hashing this with a version, so it has to survive restarts or the machine
    re-rolls the dice on every launch.

    Deliberately not derived from a MAC address or a hostname: those identify
    the person's hardware, travel further than intended, and change when they
    should not. This is a random number that means nothing anywhere else, and
    a machine that loses it simply becomes a new machine.
    """
    try:
        existing = MACHINE_FILE.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    fresh = uuid.uuid4().hex[:16]
    try:
        MACHINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        MACHINE_FILE.write_text(fresh, encoding="utf-8")
    except OSError as e:
        # A machine that cannot write one still needs an id for this run. It
        # loses stability, not function.
        logger.warning("Could not persist a machine id: %s", e)
    return fresh


#: Where the free pool lives unless configured otherwise.
FREE_POOL_DEFAULT_URL = "https://free.nal.digital"


# Where this card works: the owner's choice, made with four checkboxes in the
# panel. `groups` is None for "every group I am in, including ones I join
# later", or a list naming exactly the groups to serve -- hub workspace ids and
# local group gids side by side, because to the owner both are "my groups".
#
# The default is everything, which is what every worker did before the choice
# existed: a config file written by an older build must keep working exactly as
# it did, not quietly start serving less.
SERVE_KEYS = ("own", "public", "free_pool")


def default_serve() -> dict:
    return {"own": True, "public": True, "free_pool": True, "groups": None}


def own_only_serve() -> dict:
    return {"own": True, "public": False, "free_pool": False, "groups": []}


def normalize_serve(raw: object) -> dict:
    """A well-formed `serve` from whatever the file held.

    Wrong types fall back as a WHOLE, loudly, to the NARROWEST useful choice:
    the owner's own account only. Not to the default -- a choice that exists to
    say "not for strangers" must not, over a typo, start serving strangers
    (`"own": "false"` would otherwise have served the public). And not to
    nothing either: a machine that refuses to start over a typo in a checkbox
    setting earns nothing until someone reads a traceback.
    """
    if raw is None:
        return default_serve()
    problem = ""
    if not isinstance(raw, dict):
        problem = f"expected an object, got {type(raw).__name__}"
    else:
        for key in SERVE_KEYS:
            if key in raw and not isinstance(raw[key], bool):
                problem = f"{key!r} must be true or false, got {raw[key]!r}"
                break
        groups = raw.get("groups")
        if not problem and groups is not None and not (
            isinstance(groups, list) and all(isinstance(g, str) and g.strip() for g in groups)
        ):
            problem = f"'groups' must be null or a list of ids, got {groups!r}"
    if problem:
        logger.warning(
            "Ignoring the saved choice of where this card works (%s) -- serving "
            "only your own account until it is saved again from the panel.",
            problem,
        )
        return own_only_serve()
    out = default_serve()
    for key in SERVE_KEYS:
        if key in raw:
            out[key] = raw[key]
    groups = raw.get("groups")
    if groups is not None:
        # Order kept, duplicates dropped: the list is also what the panel shows.
        out["groups"] = list(dict.fromkeys(g.strip() for g in groups))
    return out


def serve_is_default(serve: dict) -> bool:
    """Everything on the PAID hub is chosen: own, public, and all groups.

    `free_pool` is not part of it -- the paid hub never hears about the free
    pool, so it plays no part in whether the paid hub's request changes.
    """
    return bool(serve["own"] and serve["public"] and serve["groups"] is None)


def serve_is_empty(serve: dict) -> bool:
    """Nothing chosen at all -- a card that would work for nobody."""
    return not (serve["own"] or serve["public"] or serve["free_pool"]) and serve["groups"] == []


@dataclass
class WorkerConfig:
    """Persistent worker configuration."""

    # Auth (set after login)
    api_key: str = ""
    user_id: int = 0
    email: str = ""
    # OAuth device-flow refresh token (renew api_key without re-login).
    refresh_token: str = ""

    # Hub connection — defaults to the NAL production gateway via Kong.
    # Override with NAL_NET_HUB_URL=http://localhost:8160 for local dev.
    hub_url: str = field(
        default_factory=lambda: get_config_value("HUB_URL", "https://api.nal.digital/v1/net")
    )

    # The FREE pool: a second hub, run on Cloudflare, that speaks the same
    # worker protocol and pays nobody. Polled only after the paid hub has
    # nothing, so free work fills idle time and never displaces paid work.
    # "off" (or empty) turns it off; so does `--no-free-pool`.
    free_pool_url: str = field(
        default_factory=lambda: get_config_value("FREE_POOL_URL", FREE_POOL_DEFAULT_URL)
    )
    # A pool key (`nfp_...`) issued by the free pool's admin. Empty means "use
    # api_key", which the pool accepts when it can verify NAL tokens itself.
    free_pool_key: str = ""

    # Worker identity
    worker_name: str = ""
    worker_type: str = "nal_net"
    pricing_class: str = "video_gen"

    # W5 (#9): whether to advertise models this machine does not have the system
    # RAM for. Off by default, and it is a PREFERENCE, not a rule -- the panel
    # excludes those models when spawning the agent, the hub never refuses.
    # A model can fit in VRAM and still take 26 minutes because offload put the
    # weights it was not using into RAM the machine does not have; the worker
    # looks broken, the consumer waits, and nothing anywhere says why.
    advertise_underpowered: bool = False

    # Which mmgp memory profile the engine runs with. "" means "work it out
    # from this machine's RAM and VRAM"; "1".."5" pins it. It is exposed in the
    # panel because the automatic choice is a guess from two numbers, and the
    # person sitting at the machine can see what those numbers cannot: a second
    # GPU already busy with something else, a card that throttles, a laptop on
    # battery. `NAL_WAN2GP_PROFILE` in the environment still outranks this, so
    # an orchestrated deployment keeps the last word over a saved click.
    memory_profile: str = ""

    # Where this card works -- see `normalize_serve`. Normalised on every
    # construction, so nothing downstream ever meets a half-valid shape.
    serve: dict = field(default_factory=default_serve)

    def __post_init__(self) -> None:
        self.serve = normalize_serve(self.serve)

    @property
    def is_authenticated(self) -> bool:
        return bool(self.api_key and self.user_id and self.email)

    @property
    def is_provisioned(self) -> bool:
        return self.is_authenticated and bool(self.hub_url)

    @property
    def free_pool_credential(self) -> str:
        return self.free_pool_key or self.api_key

    @property
    def free_pool_ready(self) -> bool:
        """Is there a free pool to serve and something to show it?

        A pool key alone is enough: the free pool needs no NAL account, which
        is what lets a machine join it while nal-users is unreachable.
        """
        url = (self.free_pool_url or "").strip()
        return bool(url) and url.lower() != "off" and bool(self.free_pool_credential)


def save_config(cfg: WorkerConfig, path: Path = CONFIG_FILE) -> None:
    """Save config to JSON file.

    This file holds the account's API key and refresh token, and used to be
    written with a plain `write_text`: readable by every account on a Windows
    machine, and umask-dependent everywhere else. Anyone with a login on a
    shared PC could read the credentials of whoever set the worker up.
    """
    data = asdict(cfg)
    protected = write_secret_json(path, data)
    if protected is False:
        logger.warning(
            "Saved %s but could not restrict it to this account — other users "
            "on this machine may be able to read the API key.",
            path,
        )
    elif protected is None:
        # Distinct from the line above on purpose. That one states a fact about
        # the file; this one states the absence of one, and an operator who acts
        # on "may be able to read the API key" when nothing established that
        # goes looking for a problem that is probably not there.
        logger.warning(
            "Saved %s and set an owner-only ACL, but could not read it back to "
            "confirm it — unverified rather than known-bad. If it recurs, check "
            "what else has the file open.",
            path,
        )
    logger.info("Config saved to %s", path)


def load_config(path: Path = CONFIG_FILE) -> WorkerConfig | None:
    """Load config from JSON file. Returns None if not found."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Filter to only known fields to handle version changes
        known_fields = {f.name for f in WorkerConfig.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return WorkerConfig(**filtered)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("Failed to load config from %s: %s", path, e)
        return None


# Fields an operator may set from the environment, and the `NAL_NET_*` suffix
# each one reads. Credentials are included deliberately: without them there is
# no non-interactive way to configure a worker at all, because the only other
# path is `python -m worker_agent login`, which opens a BROWSER. That makes
# `Dockerfile.worker` unusable — a container has no browser, so it would print
# "Not logged in" and exit 1 — and it contradicts README.md, which has
# documented `NAL_NET_API_KEY` / `NAL_NET_USER_ID` / `NAL_NET_EMAIL` /
# `NAL_NET_PRICING_CLASS` as supported overrides while nothing read them.
_ENV_OVERRIDABLE: dict[str, str] = {
    "api_key": "API_KEY",
    "user_id": "USER_ID",
    "email": "EMAIL",
    "hub_url": "HUB_URL",
    "free_pool_url": "FREE_POOL_URL",
    "free_pool_key": "FREE_POOL_KEY",
    "worker_name": "WORKER_NAME",
    "worker_type": "WORKER_TYPE",
    "pricing_class": "PRICING_CLASS",
}


def apply_env_overrides(cfg: WorkerConfig) -> WorkerConfig:
    """Overlay `NAL_NET_*` variables (and their aliases) onto `cfg`, in place.

    Environment WINS over the saved file. That is the direction README.md
    promises ("Override config with env vars"), and it is the one that makes
    orchestrated deployments work: the image ships whatever config it was built
    with, and the operator's env is what actually decides.

    An unset or empty variable changes nothing, so exporting a partial set (say
    only `NAL_NET_HUB_URL`) leaves the rest of a logged-in config intact.
    """
    for field_name, env_suffix in _ENV_OVERRIDABLE.items():
        raw = os.environ.get(f"NAL_NET_{env_suffix}", "").strip() or _alias_value(env_suffix)
        if not raw:
            continue
        if field_name == "user_id":
            try:
                setattr(cfg, field_name, int(raw))
            except ValueError:
                # Loud, not silent: a typo'd NAL_NET_USER_ID would otherwise
                # leave user_id at 0, and `is_authenticated` treats 0 as "not
                # logged in" — an authentication failure that looks nothing
                # like a bad env var.
                logger.warning(
                    "NAL_NET_USER_ID=%r is not an integer — ignoring it; "
                    "the worker will use the saved user_id (%s)",
                    raw,
                    cfg.user_id,
                )
            continue
        setattr(cfg, field_name, raw)
    return cfg


def get_active_config() -> WorkerConfig:
    """Load the saved config, then let the environment override it.

    Precedence: `NAL_NET_*` env > `.worker/config.json` > dataclass defaults.
    """
    cfg = load_config() or WorkerConfig()
    return apply_env_overrides(cfg)


# Module-level vars used by other modules
HUB_URL = get_config_value("HUB_URL", "https://api.nal.digital/v1/net")
WAN2GP_URL = get_config_value("WAN2GP_URL", "http://localhost:8050")
WORKER_TYPE = get_active_config().worker_type
PRICING_CLASS = get_active_config().pricing_class

# Self-update of worker_agent code (manifest-based, signed).
#
# ON by default since 24.09.2026. It used to ship dormant (empty URL) until a
# distribution host existed; it does -- the R2 bucket behind models.nal.digital,
# the same one `scripts/publish-agent-update.py` writes to -- and a worker built
# without a channel can never be reached by the fix for its own bugs. Every
# failure here is fail-open (`self_update.check_and_update`): a missing or
# unreachable manifest leaves the worker running the code it has.
#
# The published path lives in two files -- here and in the publish script's
# BUCKET_HOST/PREFIX -- and `tests/test_the_update_channel_is_on_and_signed.py`
# reads both.
# Override via env NAL_NET_AGENT_UPDATE_URL=<manifest url>.
DEFAULT_AGENT_UPDATE_URL = "https://models.nal.digital/agent/manifest.json"
AGENT_UPDATE_URL = get_config_value("AGENT_UPDATE_URL", "") or DEFAULT_AGENT_UPDATE_URL

# Ed25519 public key, base64url, that release manifests must be signed with.
#
# Chosen 24.09.2026, before the first public build, because it cannot be added
# afterwards: a worker that shipped without a key accepts unsigned manifests
# forever, and `sha256` in a manifest only proves the tarball matches what that
# same manifest named -- whoever can serve the manifest can serve any code.
#
# The private half is NOT in this repository: it lives with the person who
# signs releases (`~/.nal/agent-release-key.pem`, default of the publish
# script). Losing it strands every worker built with this line; rotating it is
# a signed update that ships a new value here.
#
# An EMPTY env value does not switch signing off: `or` falls back to the baked
# key, because a stray `NAL_NET_AGENT_RELEASE_KEY=` in a service file turning
# the channel into "run whatever the manifest says" is not a setting anybody
# means to make. A different valid key still overrides (a staging channel).
# Override via env NAL_NET_AGENT_RELEASE_KEY=<base64url key>.
DEFAULT_AGENT_RELEASE_KEY = "49TDi59WGc84iwVG9VTNJboeZTTrhMgpoUF0spXby6Y"
AGENT_RELEASE_KEY = get_config_value("AGENT_RELEASE_KEY", "") or DEFAULT_AGENT_RELEASE_KEY

# Rendezvous server for groups whose ticket uses the `nal` discovery profile.
# Deliberately config rather than a constant in the ticket format: which host
# NAL happens to run is a deployment detail, and baking it into issued tickets
# would make moving it a re-issue for every group. Empty means the profile has
# nowhere to go and discovery falls back to the local network, which is said out
# loud rather than left to look like an empty group.
#
# A rendezvous stores opaque HMAC'd frames keyed by sha256(group id): it cannot
# read them, forge them, route work, or name the groups it holds.
# Override via env NAL_NET_GROUP_RENDEZVOUS_URL=<https url>.
GROUP_RENDEZVOUS_URL = get_config_value("GROUP_RENDEZVOUS_URL", "")
# Master kill-switch; empty URL OR enabled=false both disable self-update.
AGENT_UPDATE_ENABLED = get_config_value("AGENT_UPDATE_ENABLED", "true").lower() not in (
    "false",
    "0",
    "no",
    "",
)
