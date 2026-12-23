from __future__ import annotations

import json

import httpx
import pytest
from conftest import make_factsheet

from dailybriefing.qa import run_qa
from dailybriefing.scripts import (
    GeminiProvider,
    LLMUnavailableError,
    MockProvider,
    OpenAICompatibleProvider,
    ScriptGenerationError,
    build_prompts,
    generate_script,
    get_provider,
)


class ScriptedProvider:
    name = "scripted"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate_json(self, system, user):
        self.prompts.append((system, user))
        return self.outputs.pop(0)


def _valid_json(profile, level_id, fs):
    return MockProvider(profile, profile.level(level_id), fs).generate_json("", "")


def test_mock_script_passes_qa_for_every_level(de_profile, fr_profile):
    for profile in (de_profile, fr_profile):
        fs = make_factsheet(profile)
        for level_id in profile.level_ids:
            script = generate_script(profile, level_id, fs, provider=get_provider("mock", profile=profile,
                                                                                  level=profile.level(level_id), factsheet=fs))
            assert [s.label for s in script.sections] == [s.label for s in profile.episode.sections]
            report = run_qa(profile, fs, script)
            assert report.passed, report.issues


def test_prompt_is_built_from_profile(de_profile):
    fs = make_factsheet(de_profile)
    level = de_profile.level("C1")
    system, user = build_prompts(de_profile, level, fs, ["fix X"])
    assert "German" in system and "de-DE" in system and "C1" in system
    assert level.style_instructions in system
    assert f"{level.target_words_min}–{level.target_words_max}" in system
    for section in de_profile.episode.sections:
        assert section.id in user and section.label in user
    assert '"3,5"' in user and "2025-03-12" in user
    assert "fix X" in user


def test_sources_come_from_factsheet_not_model(de_profile):
    fs = make_factsheet(de_profile)
    data = json.loads(_valid_json(de_profile, "B2", fs))
    data["sources"] = [{"title": "fake", "url": "https://invented.example"}]
    script = generate_script(de_profile, "B2", fs, provider=ScriptedProvider([json.dumps(data)]))
    assert [s.url for s in script.sources] == [fs.url]


def test_retries_on_invalid_json_then_succeeds(de_profile):
    fs = make_factsheet(de_profile)
    provider = ScriptedProvider(["not json", "```json\n" + _valid_json(de_profile, "B2", fs) + "\n```"])
    script = generate_script(de_profile, "B2", fs, provider=provider, max_attempts=3)
    assert script.attempts == 2
    assert "not valid JSON" in provider.prompts[1][1]


def test_retries_with_structural_feedback(de_profile):
    fs = make_factsheet(de_profile)
    good = json.loads(_valid_json(de_profile, "B2", fs))
    bad = dict(good, sections=good["sections"][:2])
    provider = ScriptedProvider([json.dumps(bad), json.dumps(good)])
    script = generate_script(de_profile, "B2", fs, provider=provider)
    assert script.attempts == 2
    assert "sections must be exactly" in provider.prompts[1][1]


def test_gives_up_after_max_attempts(de_profile):
    fs = make_factsheet(de_profile)
    with pytest.raises(ScriptGenerationError):
        generate_script(de_profile, "B2", fs, provider=ScriptedProvider(["x", "y"]), max_attempts=2)


def test_rejects_factsheet_from_other_profile(de_profile, fr_profile):
    with pytest.raises(ScriptGenerationError):
        generate_script(de_profile, "B2", make_factsheet(fr_profile), provider=ScriptedProvider([]))


def test_gemini_provider_request_and_parse():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]})

    provider = GeminiProvider("k", "gemini-test", httpx.Client(transport=httpx.MockTransport(handler)))
    assert provider.generate_json("sys", "usr") == '{"a": 1}'
    assert seen["url"].endswith("/models/gemini-test:generateContent")
    assert seen["key"] == "k"
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_gemini_retries_on_429():
    responses = [httpx.Response(429, headers={"retry-after": "1"}),
                 httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})]
    sleeps = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: responses.pop(0)))
    assert GeminiProvider("k", "m", client, sleep=sleeps.append).generate_json("s", "u") == "{}"
    assert sleeps == [1.0]


def test_gemini_falls_back_to_next_model_on_503():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if "/primary:" in str(request.url):
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GeminiProvider("k", "primary", client, fallback_models=["backup"], sleep=lambda s: None)
    assert provider.generate_json("s", "u") == "{}"
    assert sum("/primary:" in u for u in seen) == 4 and seen[-1].endswith("/backup:generateContent")


def test_gemini_timeout_is_unavailable_and_falls_back():
    def handler(request):
        if "/primary:" in str(request.url):
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert GeminiProvider("k", "primary", client, fallback_models=["backup"]).generate_json("s", "u") == "{}"
    with pytest.raises(LLMUnavailableError, match="timed out"):
        GeminiProvider("k", "primary", client).generate_json("s", "u")


def test_llm_outage_is_not_reprompted(de_profile):
    calls = []

    class DownProvider:
        name = "down"

        def generate_json(self, system, user):
            calls.append(1)
            raise LLMUnavailableError("LLM HTTP 503: high demand", 503)

    with pytest.raises(LLMUnavailableError):
        generate_script(de_profile, "B2", make_factsheet(de_profile), provider=DownProvider(), max_attempts=3)
    assert len(calls) == 1


def test_gemini_blocked_response_raises():
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})))
    with pytest.raises(ScriptGenerationError, match="SAFETY"):
        GeminiProvider("k", "m", client).generate_json("s", "u")


def test_openai_compatible_provider():
    def handler(request):
        assert request.headers["authorization"] == "Bearer k"
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert OpenAICompatibleProvider("groq", "https://api.groq.com/openai/v1", "k", "m", client).generate_json("s", "u") == "{}"


def test_missing_api_key_is_clear_error(de_profile, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fs = make_factsheet(de_profile)
    with pytest.raises(ScriptGenerationError, match="GEMINI_API_KEY"):
        get_provider("gemini", profile=de_profile, level=de_profile.level("B2"), factsheet=fs)
