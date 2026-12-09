from worker_agent.r2_uploader import build_r2_key, result_public_url


def test_build_r2_key():
    key = build_r2_key(job_id="abc-123", filename="output.mp4")
    assert "abc-123" in key
    assert key.endswith("output.mp4")
    assert key.startswith("results/")


def test_result_public_url():
    url = result_public_url("results/abc-123/output.mp4")
    assert url.startswith("https://")
    assert "abc-123" in url
