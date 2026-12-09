"""Tests for runtime plugin system."""


def test_registry_register_and_find():
    from runtimes.registry import RuntimeInfo, RuntimeRegistry
    from worker_agent.runtime_adapter import GPUInfo

    reg = RuntimeRegistry()
    info = RuntimeInfo(
        id="test",
        name="Test Runtime",
        installed=True,
        enabled=True,
        capabilities=["model_a", "model_b"],
        gpu_info=GPUInfo(model="Test GPU", vram_mb=8000),
    )
    # Create a mock adapter
    info.adapter = object()  # Just needs to be truthy for enabled()
    reg.register(info)

    assert len(reg.all()) == 1
    assert len(reg.enabled()) == 1
    assert reg.get("test") is not None
    assert reg.find_runtime_for_model("model_a") is not None
    assert reg.find_runtime_for_model("unknown") is None


def test_registry_all_capabilities():
    from runtimes.registry import RuntimeInfo, RuntimeRegistry

    reg = RuntimeRegistry()
    r1 = RuntimeInfo(id="r1", name="R1", installed=True, enabled=True, capabilities=["a", "b"])
    r1.adapter = object()
    r2 = RuntimeInfo(id="r2", name="R2", installed=True, enabled=True, capabilities=["c"])
    r2.adapter = object()
    reg.register(r1)
    reg.register(r2)

    caps = reg.all_capabilities()
    assert set(caps) == {"a", "b", "c"}


def test_ollama_adapter_init():
    from runtimes.ollama_runtime import OllamaAdapter
    adapter = OllamaAdapter("http://localhost:11434")
    assert adapter._base_url == "http://localhost:11434"


def test_ollama_is_installed():
    from runtimes.ollama_runtime import is_installed
    # Just verify function runs without error
    result = is_installed()
    assert isinstance(result, bool)


def test_wan2gp_runtime_info():
    from runtimes.wan2gp_runtime import create_wan2gp_runtime
    info = create_wan2gp_runtime()
    assert info.id == "wan2gp"
    assert info.category == "inference"


def test_text_runtime_adapter_protocol():
    from worker_agent.runtime_adapter import TextRuntimeAdapter
    # Just verify the class exists and is a protocol
    assert hasattr(TextRuntimeAdapter, "result_text")
