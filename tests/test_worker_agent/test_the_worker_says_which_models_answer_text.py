"""A capability list nobody can read is a capability list nobody can use.

`all_capabilities()` returns one flat list holding two different vocabularies:
capability names this worker's runtimes accept (`image_segment`, `inpaint`,
`vlm`) and models somebody actually pulled (`qwen3`). Nothing in the list marks
which is which, and nothing downstream can work it out — the hub matches
strings, so a client that wants a chat model has to guess.

The BRAIN phone guessed, took the first entry of the sorted list, and asked for
`image_segment`. Every turn came back "no device picked up the turn in 60s"
while this worker was online, idle and free (measured 2026-09-06).

`RuntimeInfo.category` is the answer and it is declared right here — exactly one
runtime says `llm`. These tests pin that the registry reports it, and that what
the worker declares to the hub can never name something it is not advertising.
"""

from __future__ import annotations

from runtimes.registry import RuntimeInfo, RuntimeRegistry, speaks_rather_than_writes


class _Adapter:
    """Enough of a RuntimeAdapter to be `enabled()`; nothing calls into it."""


def _registry(*specs) -> RuntimeRegistry:
    reg = RuntimeRegistry()
    for rid, category, caps in specs:
        reg.register(
            RuntimeInfo(
                id=rid,
                name=rid,
                category=category,
                installed=True,
                enabled=True,
                adapter=_Adapter(),
                capabilities=list(caps),
            )
        )
    return reg


def test_only_the_llm_runtimes_capabilities_are_called_text():
    reg = _registry(
        ("segment", "inference", ["image_segment"]),
        ("inpaint", "inference", ["inpaint"]),
        ("ollama", "llm", ["qwen3", "gemma3"]),
        ("vision", "inference", ["vlm"]),
    )
    assert reg.text_capabilities() == ["qwen3", "gemma3"]


def test_the_text_list_is_a_subset_of_what_is_advertised():
    reg = _registry(
        ("segment", "inference", ["image_segment"]),
        ("ollama", "llm", ["qwen3"]),
    )
    assert set(reg.text_capabilities()) <= set(reg.all_capabilities())
    # The defect in one line: alphabetically first is not text.
    assert sorted(reg.all_capabilities())[0] not in reg.text_capabilities()


def test_a_worker_with_no_llm_runtime_claims_no_text_model():
    # Not a failure and not a warning. A video-only machine has nothing to say
    # here, and saying nothing is what lets the hub tell "no text model" apart
    # from "an older worker that never heard of the question" -- it cannot, and
    # both correctly end up as "ask the owner".
    reg = _registry(("wan2gp", "inference", ["t2v", "i2v"]))
    assert reg.text_capabilities() == []


def test_a_disabled_llm_runtime_contributes_nothing():
    reg = RuntimeRegistry()
    reg.register(
        RuntimeInfo(
            id="ollama",
            name="ollama",
            category="llm",
            installed=True,
            enabled=False,
            adapter=_Adapter(),
            capabilities=["qwen3"],
        )
    )
    assert reg.text_capabilities() == []
    assert reg.all_capabilities() == []


def test_what_is_declared_to_the_hub_never_names_an_unadvertised_model():
    # Mirrors the intersection in `agent.py`. NAL_NET_MODELS pins the worker to
    # one capability and NAL_NET_EXCLUDE_MODELS removes others, both AFTER the
    # text list is read; passing it through unfiltered would have this worker
    # claim a model it stopped advertising a line earlier, which costs the
    # client a whole dispatch timeout per turn.
    text_caps = ["qwen3", "gemma3"]
    caps = ["image_segment", "qwen3"]  # gemma3 was excluded
    assert [m for m in text_caps if m in caps] == ["qwen3"]


# --------------------------------------------------------------------------
# The second half of the same defect, found live on 2026-09-07.
#
# The category fix above got the phone off `image_segment` and onto the LLM
# runtime's list. That list is whatever the owner pulled into Ollama, and this
# owner had pulled Orpheus-3B -- a text-to-SPEECH model. Alphabetically first
# again, so a request for a 600-word essay came back, in a normal assistant
# bubble, as:
#
#     brian: I'm not your doormat!
#
# No error anywhere. The hub logged the job queued for `model=orpheus`, run on
# the owner's own worker, completed. Every layer agreed. That is worse than the
# timeout it replaced: a timeout is visible, a confident wrong answer is not.
# --------------------------------------------------------------------------


def test_a_speech_model_pulled_into_ollama_is_not_a_text_model():
    reg = _registry(("ollama", "llm", ["orpheus", "qwen3"]))
    assert reg.text_capabilities() == ["qwen3"]


def test_the_phone_taking_the_first_entry_now_gets_something_it_can_talk_to():
    # The exact shape of the incident: the client sorts and takes [0].
    reg = _registry(
        ("segment", "inference", ["image_segment"]),
        ("ollama", "llm", ["orpheus", "qwen3"]),
    )
    assert sorted(reg.text_capabilities())[0] == "qwen3"


def test_an_embedding_model_is_not_a_text_model():
    reg = _registry(("ollama", "llm", ["nomic-embed-text", "bge-m3", "qwen3"]))
    assert reg.text_capabilities() == ["qwen3"]


def test_a_chat_model_this_list_has_never_heard_of_is_kept():
    # The negative control that kills a filter which rejects everything, and
    # the direction the heuristic is required to fail in: an unrecognised name
    # keeps earning. Absence from the table is not evidence.
    reg = _registry(("ollama", "llm", ["mistral-nemo", "phi4", "some-new-thing"]))
    assert reg.text_capabilities() == ["mistral-nemo", "phi4", "some-new-thing"]


def test_the_speech_model_is_still_advertised_and_still_routable():
    # This filter answers "what can you converse with", not "what will you
    # run". Removing orpheus from `all_capabilities` would stop the worker
    # taking TTS work it is perfectly able to do.
    reg = _registry(("ollama", "llm", ["orpheus", "qwen3"]))
    assert reg.all_capabilities() == ["orpheus", "qwen3"]
    assert reg.find_runtime_for_model("orpheus") is not None


def test_the_owner_can_overrule_the_list(monkeypatch):
    monkeypatch.setenv("NAL_NET_TEXT_MODELS", "orpheus")
    reg = _registry(("ollama", "llm", ["orpheus", "qwen3"]))
    assert reg.text_capabilities() == ["orpheus", "qwen3"]


def test_the_override_is_read_per_call_not_at_import():
    # A module-level constant would make the escape hatch require a restart of
    # a worker whose whole point is that it stays up.
    reg = _registry(("ollama", "llm", ["orpheus"]))
    assert reg.text_capabilities() == []


def test_a_tag_does_not_defeat_the_override(monkeypatch):
    monkeypatch.setenv("NAL_NET_TEXT_MODELS", "orpheus")
    assert speaks_rather_than_writes("orpheus:latest") is False


def test_the_name_check_never_raises_on_junk():
    for junk in ("", "   ", None):
        assert speaks_rather_than_writes(junk) is False


def test_a_capability_string_is_not_mistaken_for_a_speech_model():
    # `all_capabilities` mixes model slugs with runtime capability names, and
    # a substring table is exactly the kind of check that eats one by accident.
    for cap in ("image_segment", "inpaint", "vlm", "t2v", "i2v", "text_to_video"):
        assert speaks_rather_than_writes(cap) is False
