"""Fail if `worker_agent/content_crypto.py` has drifted from its source.

The envelope format has two implementations by construction: the client seals
and the worker opens. They are the same file, vendored, because the worker
builds a standalone package around an embedded interpreter and has no package
registry to install from at build time.

A vendored file with nothing watching it is a copy that diverges, and this
particular divergence is unusually nasty: the two sides still run, still
produce envelopes, and the mismatch surfaces as "decryption failed" on whichever
machine did *not* get the edit. So CI downloads the source and diffs it.

Run locally against a checkout instead::

    python scripts/check_vendored_crypto.py --against ../../shared/nal-content-crypto

Exit codes: 0 identical, 1 drifted, 2 could not check (which CI treats as a
failure — a guard that quietly stops guarding is worse than no guard).
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDORED = ROOT / "worker_agent" / "content_crypto.py"

SOURCE_PROJECT = "nal-common-team%2Fshared%2Fnal-content-crypto"
SOURCE_FILE = "src%2Fnal_content_crypto%2F__init__.py"
RELATIVE_SOURCE = Path("src") / "nal_content_crypto" / "__init__.py"


def _normalise(text: str) -> str:
    """Line endings only. A Windows checkout and a Linux runner disagree about
    them for reasons that have nothing to do with the code, and a guard that
    cried wolf on every push would be turned off within a week."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _from_gitlab() -> str:
    base = os.environ.get("CI_API_V4_URL") or "https://gitlab.nal.digital/api/v4"
    # In CI the ref is not negotiable. Reading it from the environment there
    # would let a pipeline variable -- which anyone who can edit CI settings or
    # push a `.gitlab-ci.yml` can set -- point this guard at a branch where the
    # source has been made to match whatever is vendored. The guard would then
    # pass while the two files disagree, which is worse than not having it,
    # because the whole reason it exists is that the disagreement is invisible.
    ref = "main" if os.environ.get("CI") else os.environ.get("NAL_CRYPTO_SOURCE_REF", "main")
    url = f"{base}/projects/{SOURCE_PROJECT}/repository/files/{SOURCE_FILE}/raw?ref={ref}"
    token = os.environ.get("CI_JOB_TOKEN") or os.environ.get("GITLAB_TOKEN") or ""
    if not token:
        raise RuntimeError(
            "no CI_JOB_TOKEN or GITLAB_TOKEN — cannot read the source project. "
            "Pass --against <path to a nal-content-crypto checkout> instead."
        )
    header = "JOB-TOKEN" if os.environ.get("CI_JOB_TOKEN") else "PRIVATE-TOKEN"
    request = urllib.request.Request(url, headers={header: token})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--against",
        default="",
        help="path to a nal-content-crypto checkout; otherwise read it from GitLab",
    )
    args = parser.parse_args()

    if not VENDORED.is_file():
        print(f"FAIL: {VENDORED.relative_to(ROOT)} is missing")
        return 1

    try:
        if args.against:
            source = (Path(args.against) / RELATIVE_SOURCE).read_text(encoding="utf-8")
        else:
            source = _from_gitlab()
    except (OSError, RuntimeError, urllib.error.URLError) as exc:
        print(f"CANNOT CHECK: {exc}")
        return 2

    if _normalise(source) == _normalise(VENDORED.read_text(encoding="utf-8")):
        print("OK: the vendored copy matches nal-content-crypto")
        return 0

    print(
        "FAIL: worker_agent/content_crypto.py has drifted from\n"
        "      nal-common-team/shared/nal-content-crypto.\n\n"
        "      Edit it THERE, then copy it back:\n"
        "        cp ../../shared/nal-content-crypto/src/nal_content_crypto/__init__.py \\\n"
        "           worker_agent/content_crypto.py\n\n"
        "      Both ends of an encrypted workspace run this file. If they differ,\n"
        "      the worker and the client still run and still produce envelopes —\n"
        "      the mismatch only shows up as a decryption failure on whichever\n"
        "      machine did not get the edit."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
