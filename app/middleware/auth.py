"""Authentication middleware for NalStudio Wan2GP.

Kong API Gateway validates JWT and injects X-User-ID header.
This middleware reads the Kong-injected header. The JWT fallback (for direct
access without Kong) performs proper HS256 signature verification so that a
crafted token cannot forge a user identity.
"""
from __future__ import annotations

import logging

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)
OPEN_PATHS = {"/health", "/docs", "/openapi.json", "/redoc", "/favicon.ico"}
OPEN_PREFIXES = ("/docs", "/redoc")


# A peer we are willing to take at its word. Read off the socket, not out of
# a header, so `X-Forwarded-For: 127.0.0.1` buys nothing.
LOCAL_PEERS = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_local(request: Request) -> bool:
    client = request.client
    return bool(client and client.host in LOCAL_PEERS)


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, enabled: bool = True, trust_proxy_user_header: bool = True, **kwargs):
        super().__init__(app)
        self.enabled = enabled
        self.trust_proxy_user_header = trust_proxy_user_header

    async def dispatch(self, request: Request, call_next):
        if not self.enabled:
            return await call_next(request)
        path = request.url.path
        if path in OPEN_PATHS or any(path.startswith(p) for p in OPEN_PREFIXES):
            return await call_next(request)
        if request.method == "OPTIONS":
            return await call_next(request)

        # Primary: X-User-ID header set by Kong (already validated upstream).
        #
        # "Already validated upstream" is only true if there IS an upstream.
        # Off a gateway the header is a claim by whoever opened the socket, so
        # unless we have been told to trust it we believe it from this machine
        # only and make everyone else sign (see `trust_proxy_user_header` in
        # app/config.py).
        user_id = request.headers.get("X-User-ID")
        if user_id and not self.trust_proxy_user_header and not _is_local(request):
            logger.warning(
                "Ignoring X-User-ID from %s: this engine is not behind a gateway "
                "(trust_proxy_user_header is off), so an unsigned identity header "
                "is a claim, not a credential.",
                request.client.host if request.client else "an unknown peer",
            )
            user_id = None

        if not user_id:
            # Fallback: JWT from Authorization header for direct service-to-service
            # access (e.g. nal-media / studioagent calling wan2gp directly on the
            # internal network). We verify the signature so a crafted token cannot
            # forge a user_id.
            auth = request.headers.get("Authorization", "")
            if auth:
                token = auth.replace("Bearer ", "").strip()
                try:
                    import jwt as _jwt

                    from app.config import settings as _settings

                    payload = _jwt.decode(
                        token,
                        _settings.jwt_sign_key,
                        algorithms=["HS256"],
                    )
                    # Prefer numeric user_id claim; fall back to sub
                    user_id = str(payload.get("user_id") or payload.get("sub") or "")
                except ImportError as exc:
                    # PyJWT is declared in pyproject, so this means the
                    # interpreter running the engine was not built from it --
                    # a vendored env, a partial install. Reported apart from a
                    # bad token because the two look identical from outside
                    # and lead opposite ways: EVERY signed request 401s, and
                    # "Invalid or expired token" sends whoever is debugging it
                    # to look at the key. It is worth an hour to anyone who
                    # hits it, and it cost one to find.
                    logger.error(
                        "Cannot verify tokens: %s. The engine's interpreter is "
                        "missing PyJWT, so every signed request will be refused. "
                        "Install this service's own dependencies into it.",
                        exc,
                    )
                    return JSONResponse(
                        status_code=500,
                        content={"detail": "token verification is unavailable on this engine"},
                    )
                except Exception as exc:
                    logger.warning("JWT verification failed: %s", exc)
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid or expired token"},
                    )
            else:
                # No Kong header, no Bearer token — reject
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication required"},
                )

        request.state.user_id = user_id
        request.state.session_id = None  # Kong doesn't pass session

        return await call_next(request)
