"""Upload inference results to Cloudflare R2.

For NAL NET workers, use pre-signed URLs from Hub instead.
This module is kept for local/standalone use.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

logger = logging.getLogger("worker-agent.r2")

PUBLIC_BASE_URL = "https://models.nal.digital"


def build_r2_key(job_id: str, filename: str) -> str:
    return f"results/{job_id}/{filename}"


def result_public_url(key: str) -> str:
    return f"{PUBLIC_BASE_URL}/{key}"


async def upload_result(local_path: Path, job_id: str,
                        endpoint: str = "", access_key: str = "",
                        secret_key: str = "", bucket: str = "nalworker") -> str:
    """Upload result to R2. For NAL NET, prefer pre-signed URLs from Hub instead."""
    import boto3
    from botocore.config import Config

    filename = local_path.name
    key = build_r2_key(job_id, filename)

    def _upload():
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                retries={"max_attempts": 3, "mode": "standard"},
                s3={"addressing_style": "path"},
            ),
        )
        content_type = "video/mp4" if filename.endswith(".mp4") else "application/octet-stream"
        client.upload_file(
            str(local_path),
            bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        logger.info("Uploaded %s -> %s", local_path, key)
        return result_public_url(key)

    return await asyncio.get_running_loop().run_in_executor(None, _upload)
