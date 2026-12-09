"""Tests for worker console dashboard."""
from worker_agent.dashboard import WorkerDashboard


def test_dashboard_init():
    d = WorkerDashboard(
        gpu_model="RTX 4090",
        vram_mb=24576,
        email="test@example.com",
    )
    assert d.gpu_model == "RTX 4090"
    assert d.jobs_completed == 0
    assert d.earned_session == 0.0


def test_dashboard_record_job():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    d.record_job("job-1", "t2v", 1.25)
    assert d.jobs_completed == 1
    assert d.earned_session == 1.25
    assert len(d.recent_jobs) == 1


def test_dashboard_record_failure():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    d.record_failure("job-2", "timeout")
    assert d.jobs_failed == 1
    assert d.jobs_completed == 0


def test_dashboard_render():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    d.record_job("job-1", "t2v", 1.25)
    output = d.render()
    assert "RTX 4090" in output
    assert "test@example.com" in output
    assert "1.25" in output
    assert "ONLINE" in output


def test_dashboard_render_working():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    d.current_job = "abc12345"
    output = d.render()
    assert "WORKING" in output
    assert "abc12345" in output


def test_dashboard_uptime():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    uptime = d.uptime_str
    assert "0m" in uptime or "0h" in uptime


def test_dashboard_max_recent_jobs():
    d = WorkerDashboard(gpu_model="RTX 4090", vram_mb=24576, email="test@example.com")
    for i in range(25):
        d.record_job(f"job-{i}", "t2v", 1.0)
    assert len(d.recent_jobs) == 20
    assert d.jobs_completed == 25
