"""Only this machine's own browser may drive the panel.

## Why this file exists

The panel binds to 127.0.0.1 and that was the whole defence. It is not enough,
and the gap was demonstrated against this code rather than argued:

A page on `evil.example` publishes a 1-second-TTL DNS record, waits for the
browser to fetch it, then repoints the name at `127.0.0.1`. The browser
re-resolves and keeps treating the result as the same origin -- so the page's
own JavaScript reaches `http://evil.example:8765/api/...`, which is the panel,
**and can read the replies**. Nothing about the socket being loopback-only
stopped it, because the request really did come from loopback. The port is
guessable; there is only one.

What that bought an attacker here, all confirmed:

* `POST /api/localgroup/invite` returns a live ticket -- and a ticket carries
  the group PSK. Whoever reads the reply is a member of a group they were
  never invited to.
* `POST /api/localgroup/revoke {"everything_before_now": true}` signs a
  group-wide rotation with the founder's key.
* `POST /api/localgroup/firewall {"elevate": true}` raises a UAC dialog on the
  user's desktop, unprompted.

A second, simpler hole needed no DNS at all: a bodyless cross-origin
`fetch(url, {method: 'POST', mode: 'no-cors'})` sends no `Content-Type`, so
FastAPI falls back to the route's default body object and the handler runs.
`POST /api/localgroup/leave` that way destroys a membership, and for a
non-founder that is unrecoverable -- the ticket string is not stored anywhere
and only the founder can mint another.

## What this does

Three checks, in front of every route on the app:

1. `Host` must name loopback. A rebound page sends `Host: evil.example:8765`,
   because that is the name in the URL bar -- the header is the one thing the
   rebind cannot launder.
2. `Origin`, when the browser sends one, must also name loopback.
3. An unsafe method must carry a JSON content type. A cross-origin `fetch`
   cannot set that header without a preflight, and a preflight this app never
   answers -- so the bodyless-POST shape stops being a request at all.

Together these are ordinary web defences applied to a local app, which is
exactly the class of app that tends to skip them.

## What this deliberately does not do

It does not authenticate. Anything already running as this user can send a
loopback request with any headers it likes, and that is out of scope: code
running as the user can read `.worker/groups.json` directly. The boundary this
draws is between *this user's own browser session* and *a web page that user
happens to have open*.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse

# Names that resolve to this machine and nothing else. `0.0.0.0` is absent on
# purpose: it is a bind address, not a destination, and accepting it as a Host
# would readmit the rebinding case on hosts that resolve it locally.
LOCAL_NAMES = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})

# GET and HEAD are readable by a rebound page too, but checks 1 and 2 already
# cover them; this set is about the extra content-type requirement, which only
# makes sense where a request changes something.
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH"})

_MESSAGE = (
    "This panel only answers its own machine's browser. The request named a "
    "different host, which is what a web page trying to drive it from the "
    "outside looks like."
)


def host_of(value: str) -> str:
    """The hostname in a Host header or an Origin, lowercased, port removed.

    IPv6 keeps its brackets, since `[::1]:8765` and `[::1]` are the same host
    and stripping the brackets would make `::1` compare unequal to itself.
    """
    text = (value or "").strip().lower()
    if not text:
        return ""
    if "//" in text:
        text = urlsplit(text).netloc
    if text.startswith("["):
        end = text.find("]")
        return text[: end + 1] if end != -1 else text
    return text.split(":", 1)[0]


def is_local(value: str) -> bool:
    return host_of(value) in LOCAL_NAMES


def install(app) -> None:
    """Put the three checks in front of every route on `app`."""

    @app.middleware("http")
    async def _local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        if not is_local(host):
            # 403 rather than 404: the caller is not meant to be able to tell
            # whether the path exists, but they are certainly meant to learn
            # that this refusal is deliberate.
            return JSONResponse({"ok": False, "error": _MESSAGE}, status_code=403)

        origin = request.headers.get("origin", "")
        if origin and not is_local(origin):
            return JSONResponse({"ok": False, "error": _MESSAGE}, status_code=403)

        if request.method.upper() in UNSAFE_METHODS:
            kind = (request.headers.get("content-type", "") or "").split(";", 1)[0].strip()
            if not (kind == "application/json" or kind.endswith("+json")):
                return JSONResponse(
                    {
                        "ok": False,
                        "error": (
                            "This panel only accepts JSON. A request without a JSON "
                            "content type is how a page from elsewhere reaches a local "
                            "app without asking the browser's permission first."
                        ),
                    },
                    status_code=415,
                )

        return await call_next(request)
