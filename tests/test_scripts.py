from __future__ import annotations

import json

import httpx
import pytest
from conftest import make_factsheet

from dailybriefing.qa import run_qa
from dailybriefing.scripts import (
    DRAFT_JSON_SCHEMA,
    GeminiProvider,
    LLMUnavailableError,
    MockProvider,
    OpenAICompatibleProvider,
    QuotaExhaustedError,
    ScriptDraft,
    ScriptGenerationError,
    build_prompts,
    generate_script,
    get_provider,
    section_word_targets,
)


@pytest.fixture(autouse=True)
def _fresh_quota_state(monkeypatch):
    monkeypatch.setattr(GeminiProvider, "exhausted", set())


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
    assert '"3,5"' in user and "12. März 2025" in user and "2025-03-12" not in user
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


def _with_words(data, per_section):
    return dict(data, sections=[{"id": s["id"], "text": " ".join(["wort"] * per_section)} for s in data["sections"]])


def test_section_targets_follow_weights_and_fit_range(de_profile, fr_profile):
    for profile in (de_profile, fr_profile):
        for level in profile.levels:
            targets = section_word_targets(profile, level)
            assert level.target_words_min <= sum(targets.values()) <= level.target_words_max
            assert max(targets, key=targets.get) == "main_story"


def test_short_draft_is_expanded_not_restarted(de_profile):
    fs = make_factsheet(de_profile)
    good = json.loads(_valid_json(de_profile, "B2", fs))
    provider = ScriptedProvider([json.dumps(_with_words(good, 150)), json.dumps(good)])
    script = generate_script(de_profile, "B2", fs, provider=provider)
    assert script.attempts == 2
    first, second = provider.prompts[0][1], provider.prompts[1][1]
    assert "REVISE THIS DRAFT" not in first
    assert "REVISE THIS DRAFT" in second and "wort wort wort" in second
    assert "now 150 words, add " in second and "750 words now" in second


def test_best_draft_is_kept_when_later_ones_are_worse(de_profile):
    fs = make_factsheet(de_profile)
    good = json.loads(_valid_json(de_profile, "B2", fs))
    provider = ScriptedProvider([json.dumps(_with_words(good, n)) for n in (150, 210, 160)])
    script = generate_script(de_profile, "B2", fs, provider=provider, max_attempts=3)
    assert script.word_count == 1050
    assert "1050 words now" in provider.prompts[2][1]


def test_qa_feedback_revises_previous_script(de_profile):
    fs = make_factsheet(de_profile)
    raw = _valid_json(de_profile, "B2", fs)
    first = generate_script(de_profile, "B2", fs, provider=ScriptedProvider([raw]))
    provider = ScriptedProvider(["not json", raw])
    generate_script(de_profile, "B2", fs, provider=provider, feedback=["Remove 99"], previous=first)
    for _, user in provider.prompts:
        assert "REVISE THIS DRAFT" in user and "Remove 99" in user


DAILY_QUOTA = {"error": {"message": "You exceeded your current quota. Generate content requests per day limit "
                                    "exceeded on Free Tier. Please retry in 15h31m12.1s."}}
OK = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}


def _counting_client(responses):
    seen = []

    def handler(request):
        model = str(request.url).rsplit("/", 1)[-1].split(":")[0]
        seen.append(model)
        return responses[model]()

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_daily_quota_is_not_retried_and_skipped_afterwards():
    client, seen = _counting_client({"primary": lambda: httpx.Response(429, json=DAILY_QUOTA),
                                     "backup": lambda: httpx.Response(200, json=OK)})
    sleeps = []
    for _ in range(2):  # a new provider per level shares the quota state
        provider = GeminiProvider("k", "primary", client, fallback_models=["backup"], sleep=sleeps.append)
        provider.generate_json("s", "u")
    assert seen == ["primary", "backup", "backup"] and sleeps == []


def test_all_models_out_of_quota_raises_without_requests():
    client, seen = _counting_client({"m": lambda: httpx.Response(429, json=DAILY_QUOTA)})
    provider = GeminiProvider("k", "m", client, sleep=lambda s: None)
    for _ in range(2):
        with pytest.raises(QuotaExhaustedError):
            provider.generate_json("s", "u")
    assert seen == ["m"]


def test_overloaded_model_is_tried_last_on_the_next_call():
    client, seen = _counting_client({"primary": lambda: httpx.Response(503), "backup": lambda: httpx.Response(200, json=OK)})
    provider = GeminiProvider("k", "primary", client, fallback_models=["backup"], sleep=lambda s: None)
    provider.generate_json("s", "u")
    provider.generate_json("s", "u")
    assert seen == ["primary"] * 4 + ["backup"] * 2


def test_per_minute_limit_waits_as_google_asks():
    limited = {"error": {"message": "slow down", "details": [{"retryDelay": "7s"}]}}
    responses = [httpx.Response(429, json=limited), httpx.Response(200, json=OK)]
    sleeps = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: responses.pop(0)))
    GeminiProvider("k", "m", client, sleep=sleeps.append).generate_json("s", "u")
    assert sleeps == [7.0]


def test_strict_schema_matches_draft_model():
    assert set(DRAFT_JSON_SCHEMA["properties"]) == set(ScriptDraft.model_fields)


def _chat(handler, **kwargs):
    return OpenAICompatibleProvider("groq", "https://x.test/v1", "k", "m",
                                    httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


CHAT_OK = {"choices": [{"message": {"content": "{}"}}]}


def test_structured_output_falls_back_to_json_mode():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if bodies[-1]["response_format"]["type"] == "json_schema":
            return httpx.Response(400, json={"error": {"message": "This model does not support response format `json_schema`"}})
        return httpx.Response(200, json=CHAT_OK)

    provider = _chat(handler)
    provider.generate_json("s", "u")
    provider.generate_json("s", "u")
    assert [b["response_format"]["type"] for b in bodies] == ["json_schema", "json_object", "json_object"]
    assert "reasoning_effort" not in bodies[0]


def test_reasoning_effort_is_sent_when_set():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=CHAT_OK)

    _chat(handler, reasoning_effort="low").generate_json("s", "u")
    assert bodies[0]["reasoning_effort"] == "low"


def test_rejected_json_is_reprompted_not_an_outage(de_profile):
    fs = make_factsheet(de_profile)
    raw = _valid_json(de_profile, "B2", fs)
    responses = [httpx.Response(400, json={"error": {"message": "Failed to validate JSON", "code": "json_validate_failed"}}),
                 httpx.Response(200, json={"choices": [{"message": {"content": raw}}]})]
    script = generate_script(de_profile, "B2", fs, provider=_chat(lambda r: responses.pop(0)))
    assert script.attempts == 2
