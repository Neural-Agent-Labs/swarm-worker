"""Local API server for frontend discovery.

Runs a tiny HTTP server on a well-known port so frontends can detect
the local worker and query its capabilities.

Usage from frontend:
    fetch("http://localhost:11435/health")  // detect worker
    fetch("http://localhost:11435/capabilities")  // get available models

What this port is NOT: an inference endpoint. It answers two GETs and 404s
everything else -- there is no `/v1/chat/completions` here and never has been.
That matters because `portable-agent/goose/README.md` told people to point
`OPENAI_HOST` at `http://127.0.0.1:11435/v1`, which fails on the first turn
with an error that reads like a broken agent rather than a wrong address.

The LLM runtime speaks OpenAI itself (Ollama serves `/v1` on 11434), so
`/capabilities` now reports `openai_base`: the address a local agent should
actually use, discovered rather than guessed. Empty when no LLM runtime is
enabled, which is the honest answer -- a client that invents a URL gets a
connection refused it cannot explain.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

logger = logging.getLogger("worker-agent.local-api")

LOCAL_API_PORT = 11435  # Well-known port for NAL Worker local API


def openai_base(runtimes: list[dict[str, Any]]) -> str:
    """Where a local agent can get OpenAI-compatible chat, if anywhere.

    Only the LLM runtime can answer this, and only one does today: Ollama,
    whose own server exposes `/v1/chat/completions` at its base URL. Routing
    such a request through the worker instead would buy queueing and group
    sharing, and cost the streaming that every agent host expects -- so for
    the local, account-less case the direct address is the right one.
    """
    for r in runtimes:
        if r.get("category") != "llm":
            continue
        base = str(r.get("base_url") or "").rstrip("/")
        if base:
            return f"{base}/v1"
    return ""


async def start_local_api(capabilities: list[str], runtimes: list[dict[str, Any]]) -> None:
    """Start a minimal HTTP server for frontend discovery.

    This is intentionally minimal — no FastAPI, no dependencies.
    Just asyncio TCP server responding to GET /health and /capabilities.
    """

    async def handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            data = await asyncio.wait_for(reader.read(4096), timeout=5)
            request_line = data.decode("utf-8", errors="replace").split("\r\n")[0]
            parts = request_line.split(" ")
            if len(parts) < 2:
                # Malformed request (e.g. port scanner) — close without response
                writer.close()
                return
            method, path = parts[0], parts[1]

            # CORS headers for browser access
            cors = (
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
            )

            if method == "OPTIONS":
                response = f"HTTP/1.1 204 No Content\r\n{cors}\r\n"
                writer.write(response.encode())
                await writer.drain()
                writer.close()
                return

            if path == "/health":
                body = json.dumps({"status": "ok", "service": "nal-worker"})
                response = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{cors}\r\n"
                    f"{body}"
                )
            elif path == "/capabilities":
                body = json.dumps({
                    "capabilities": capabilities,
                    "runtimes": runtimes,
                    # Where to send OpenAI-compatible chat. "" means no LLM
                    # runtime is enabled here, which a client must treat as
                    # "not available" rather than falling back to a guess.
                    "openai_base": openai_base(runtimes),
                })
                response = (
                    f"HTTP/1.1 200 OK\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{cors}\r\n"
                    f"{body}"
                )
            else:
                body = json.dumps({"error": "not found"})
                response = (
                    f"HTTP/1.1 404 Not Found\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"{cors}\r\n"
                    f"{body}"
                )

            writer.write(response.encode())
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    try:
        server = await asyncio.start_server(handle_request, "127.0.0.1", LOCAL_API_PORT)
        logger.info("Local discovery API listening on http://localhost:%d", LOCAL_API_PORT)
        async with server:
            await server.serve_forever()
    except OSError as e:
        logger.warning("Could not start local API on port %d: %s", LOCAL_API_PORT, e)
