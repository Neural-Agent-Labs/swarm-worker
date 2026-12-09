"""Standalone minimal server: only the layers/decompose endpoint + qwen_layered.

For development and integration testing without loading wan2gp's full model
stack. Run with:

    cd B:/nalservices/inference/wan2gp
    python -m app.qwen_layered.standalone_server --port 8021 --stub
"""

from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.api.layers import router as layers_router
from app.qwen_layered.manager import QwenLayeredManager
from app.services.smart_queue import SmartQueue

logger = logging.getLogger(__name__)


def build_app(stub_mode: bool, ckpt_dir: str, dtype: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mgr = QwenLayeredManager(
            stub_mode=stub_mode,
            ckpt_dir=ckpt_dir,
            dtype=dtype,
        )
        app.state.qwen_layered_manager = mgr
        sq = SmartQueue()
        sq.start(managers={"qwen_layered": mgr})
        app.state.smart_queue = sq
        logger.info("standalone qwen_layered server ready (stub_mode=%s)", stub_mode)
        yield

    app = FastAPI(title="wan2gp qwen_layered standalone", lifespan=lifespan)
    app.include_router(layers_router, prefix="/api/layers")
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8021)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--stub", action="store_true",
                        help="Run in stub mode (no real model load).")
    parser.add_argument("--ckpt-dir", default="ckpts")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = build_app(stub_mode=args.stub, ckpt_dir=args.ckpt_dir, dtype=args.dtype)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
