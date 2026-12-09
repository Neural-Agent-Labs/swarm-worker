"""What the elevated child runs. Nothing else should import this.

Started by `firewall.request_elevation` as

    python -I <absolute path to this file> <tcp_port> <udp_port>

and that shape is the point of the file.

`python -m worker_agent ...` puts the current directory at the head of
`sys.path`, and the shipped launcher exports `PYTHONPATH` pointing at the
unzipped folder. Both are user-writable, so anything already running as this
user could drop its own `worker_agent/` next to the panel and wait for
somebody to press the firewall button: the consent dialog names the bundled
`python.exe`, and the code that runs as Administrator is theirs.

`-I` closes that -- it ignores `PYTHONPATH` and every other environment knob,
and refuses to prepend a directory it was not told about. Which leaves the
package unimportable by name, so this file names it: the one absolute path it
was itself loaded from.

The arguments are two integers and nothing else. The command line is built by
`Start-Process -ArgumentList`, which joins on spaces, so an argument that can
contain a space is an argument that can arrive in pieces -- a `-c` payload did
exactly that, and the child died on `import` alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Before any `worker_agent` import: under -I this is the only way to find it,
# and naming it explicitly is what stops a different copy answering.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worker_agent.p2p.firewall import ensure_rules  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: _elevate.py <tcp_port> <udp_port>")
        return 2
    try:
        tcp, udp = int(argv[0]), int(argv[1])
    except ValueError:
        print("both arguments must be port numbers")
        return 2
    ok, message = ensure_rules(tcp, udp)
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
