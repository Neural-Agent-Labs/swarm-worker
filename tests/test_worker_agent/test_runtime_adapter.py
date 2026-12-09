"""The shapes every runtime adapter speaks, and who implements the protocol.

This was `test_wan2gp_adapter.py`, and it tested `worker_agent/wan2gp_adapter.py`
-- a second copy of the engine adapter that nothing imported and that had drifted
into sending no credentials and advertising capabilities its `submit()` could
not serve. The copy is gone (see `tests/test_one_engine_adapter.py` for what
keeps it gone); the dataclass contracts it happened to cover are real and live
on here, against the module that actually defines them.
"""

from __future__ import annotations

from worker_agent.runtime_adapter import GPUInfo, JobStatus, RuntimeAdapter


def test_the_engine_adapter_implements_the_protocol():
    """Asserted against `runtimes/`, which is what `discover_runtimes()` builds.
    The old version of this test asserted it about a class no code path ever
    constructed, so it stayed green while the real adapter was free to drift."""
    from runtimes.wan2gp_runtime import Wan2GPAdapter

    assert isinstance(Wan2GPAdapter(base_url="http://localhost:8050"), RuntimeAdapter)


def test_job_status_dataclass():
    status = JobStatus(state="running", progress=0.5, step=25, total_steps=50)
    assert status.progress == 0.5
    assert not status.is_done


def test_job_status_is_done():
    assert JobStatus(state="completed", progress=1.0).is_done
    assert JobStatus(state="failed", error="oom").is_done
    assert not JobStatus(state="running").is_done


def test_gpu_info_defaults():
    info = GPUInfo()
    assert info.model == "Unknown"
    assert info.vram_mb == 0
