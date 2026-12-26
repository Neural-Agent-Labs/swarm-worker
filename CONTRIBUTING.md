# Contributing to SWARM Worker

This repository on GitHub is a copy, made from the repository the worker is
developed in. A pull request is applied there and comes back with the next
copy, so expect it to be closed rather than merged.

## Commit hygiene

**One feature per commit.** Never mix t2i wiring with photo3d, pose, depth,
seethrough, GS, or any other manager plumbing in the same commit. Mixed
commits make the bisect log unreadable when a regression lands and force
reviewers to context-switch mid-diff.

If you find yourself touching files in two unrelated subsystems
(`app/t2i/*` and `app/photo3d/*`, for example) inside one branch:

1. Split the work into two branches (or two commits on the same branch),
   one per subsystem.
2. Land them in dependency order — the lower-level plumbing first, the
   user-visible feature last.
3. Each commit message names exactly one subsystem in its subject line
   (e.g. `t2i: add hidream alias`, `photo3d: switch to DepthAnythingV2 vitl`).

Cross-cutting changes (SmartQueue, WanGPSession, `app/config.py`) are the
exception — and even those should be a standalone commit ahead of the
feature commits that depend on them, not bundled in.

## Scope policy

- New manager subsystem? Drop it under `app/<subsystem>/` and wire it
  through `app/main.py` lifespan + `app/api/<subsystem>.py`. Do NOT add
  inference logic to existing managers as a shortcut.
- Routing to upstream Wan2GP must go through `app/services/wangp_session.py`
  (single GPU lock holder). Never bypass it.
- SmartQueue category enum (`TaskCategory`) is append-only — removing a
  category breaks downstream affinity heuristics in production.

## Linting + tests

- `ruff check .` must be clean before push.
- Add tests under `tests/test_<subsystem>.py`. New SmartQueue affinity
  rules in particular need a regression test in
  `tests/test_smart_queue_v2.py`.
