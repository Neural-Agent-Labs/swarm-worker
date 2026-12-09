"""Peer-to-peer group networking for the worker.

`worker_agent.group` issues and checks the credential; this package is what
finally presents one. Four pieces that can be read separately:

    wire.py       handshake + session encryption (both sides)
    beacon.py     finding peers on a LAN, with no server anywhere
    node.py       the peer that HOLDS work: queue, RPC, blob store
    client.py     `GroupTransport` -- a `worker_agent.transport.Transport`

The invariants from `docs/P2P_GROUPS.md` hold throughout: no central service,
no billing, no NAL account. Nothing in this package imports `worker_agent.auth`
or reads `cfg.api_key`, and `tests/test_worker_agent/test_p2p_invariants.py`
enforces that rather than trusting it.
"""
