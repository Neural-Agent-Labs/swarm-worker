"""Redis client singleton for Wan2GP service."""
from __future__ import annotations

import logging

import redis.asyncio as redis

logger = logging.getLogger(__name__)

_pool: redis.ConnectionPool | None = None
_client: redis.Redis | None = None


async def init_redis(url: str = "redis://localhost:6379/0") -> None:
    """Initialize the Redis connection pool and client.

    Logs a warning and returns gracefully if Redis is unreachable,
    allowing the service to operate with in-memory fallback only.
    """
    global _pool, _client
    try:
        _pool = redis.ConnectionPool.from_url(url, decode_responses=True)
        _client = redis.Redis(connection_pool=_pool)
        await _client.ping()
        logger.info("Redis connected: %s", url)
    except Exception as exc:
        logger.warning("Redis unavailable (%s) — using in-memory fallback: %s", url, exc)
        _client = None
        if _pool:
            try:
                await _pool.aclose()
            except Exception:
                pass
            _pool = None


async def close_redis() -> None:
    """Close the Redis client and connection pool."""
    global _pool, _client
    if _client:
        try:
            await _client.aclose()
        except Exception:
            pass
        _client = None
    if _pool:
        try:
            await _pool.aclose()
        except Exception:
            pass
        _pool = None
    logger.info("Redis connection closed")


def get_redis() -> redis.Redis | None:
    """Return the Redis client, or None if not initialized / unavailable."""
    return _client
