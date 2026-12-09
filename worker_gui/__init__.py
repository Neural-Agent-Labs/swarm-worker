"""Graphical front-end for the HIVE SWARM worker.

The shipped launcher (`launcher_ui.py`) is an arrow-key TUI: it presumes the
operator is comfortable in a terminal. The people this worker targets run a
gaming PC, so the package now opens a real UI in their browser instead.

`server.py` is a thin FastAPI shell over the SAME functions the TUI drives
(`launcher.py`, `model_manager.py`, `worker_agent.auth`) — no logic is
duplicated here, so the two front-ends cannot drift apart in behaviour.
"""
