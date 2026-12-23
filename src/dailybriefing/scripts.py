"""Level-branched learning-episode scripts via a provider-agnostic LLM layer.

Prompts are assembled from the profile (language, level style, sections,
word targets, compliance limits); nothing language-specific is hardcoded.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from typing import Callable, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from .config import LevelConfig, ProfileConfig
from .models import BriefingScript, FactSheet, ScriptSection, VocabItem, count_words

log = logging.getLogger(__name__)

PROVIDER_ENV = "LLM_PROVIDER"
DEFAULT_PROVIDER = "gemini"
MAX_SOURCE_CHARS_IN_PROMPT = 12000


class ScriptGenerationError(RuntimeError):
    pass


class LLMUnavailableError(ScriptGenerationError):
    """The LLM service itself failed (HTTP error / overload), not the content.

    Re-prompting cannot fix this, so callers should stop instead of retrying.
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


TRANSIENT_STATUSES = (429, 500, 502, 503, 504)


# --------------------------------------------------------------------------- #
# Draft schema the LLM must return (labels & sources are filled in by us).
# --------------------------------------------------------------------------- #


class DraftSection(BaseModel):
    id: str
    text: str = Field(min_length=1)


class ScriptDraft(BaseModel):
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    sections: list[DraftSection]
    vocabulary: list[VocabItem]
    redemittel: list[str] = Field(default_factory=list)
    comprehension_questions: list[str]


DRAFT_JSON_SHAPE = {
    "title": "string — episode title in the target language",
    "summary": "string — exactly 2 short lines in the target language",
    "sections": [{"id": "<section id>", "text": "string — spoken narration"}],
    "vocabulary": [{"term": "string", "gloss": "string (English)", "example": "string (target language)"}],
    "redemittel": ["string"],
    "comprehension_questions": ["string"],
}


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #


class LLMProvider(Protocol):
    name: str

    def generate_json(self, system: str, user: str) -> str: ...


def _post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    label = url.rsplit("/", 1)[-1]
    for attempt in range(retries + 1):
        log.info("LLM request %s (attempt %d/%d), waiting for response...", label, attempt + 1, retries + 1)
        started = time.monotonic()
        try:
            response = _interruptible(lambda: client.post(url, headers=headers, json=payload))
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(f"LLM request timed out after {time.monotonic() - started:.0f}s "
                                      f"({type(exc).__name__}); raise LLM_TIMEOUT_S or retry later") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailableError(f"LLM connection failed: {exc!r}") from exc
        log.info("LLM response HTTP %s in %.1fs", response.status_code, time.monotonic() - started)
        if response.status_code in TRANSIENT_STATUSES and attempt < retries:
            delay = float(response.headers.get("retry-after", 0) or 2 ** (attempt + 2) + random.uniform(0, 1))
            log.warning("LLM HTTP %s, retrying in %.0fs (%d/%d)", response.status_code, delay, attempt + 1, retries)
            sleep(min(delay, 60))
            continue
        if response.is_error:
            raise LLMUnavailableError(f"LLM HTTP {response.status_code}: {_error_message(response)}",
                                      response.status_code)
        return response.json()
    raise LLMUnavailableError("LLM retries exhausted")  # pragma: no cover


def _interruptible(fn: Callable[[], httpx.Response]) -> httpx.Response:
    """Run a blocking call in a daemon thread so Ctrl+C works while waiting.

    On Windows a blocking socket read is not interrupted by Ctrl+C; polling
    from the main thread returns control to Python twice a second.
    """
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(0.5)
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["result"]  # type: ignore[return-value]


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except Exception:
        return response.text[:500]


class GeminiProvider:
    name = "gemini"
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str, client: httpx.Client, *, fallback_models: list[str] | None = None,
                 sleep=time.sleep):
        self._api_key, self._model, self._client, self._sleep = api_key, model, client, sleep
        self._models = [model] + [m for m in (fallback_models or []) if m and m != model]

    def generate_json(self, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.7},
        }
        for i, model in enumerate(self._models):
            try:
                data = _post_with_retry(
                    self._client,
                    f"{self.BASE_URL}/{model}:generateContent",
                    headers={"x-goog-api-key": self._api_key},
                    payload=payload,
                    sleep=self._sleep,
                )
                break
            except LLMUnavailableError as exc:
                if (exc.status_code is None or exc.status_code in TRANSIENT_STATUSES) and i + 1 < len(self._models):
                    log.warning("Gemini model %s unavailable (%s); falling back to %s", model, exc, self._models[i + 1])
                    continue
                raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError) as exc:
            reason = data.get("promptFeedback") or data.get("candidates", [{}])[0].get("finishReason")
            raise ScriptGenerationError(f"Gemini returned no content ({reason})") from exc


class OpenAICompatibleProvider:
    """OpenAI Chat Completions API; also used for Groq's compatible endpoint."""

    def __init__(self, name: str, base_url: str, api_key: str, model: str, client: httpx.Client, *, sleep=time.sleep):
        self.name = name
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key, self._model, self._client, self._sleep = api_key, model, client, sleep

    def generate_json(self, system: str, user: str) -> str:
        data = _post_with_retry(
            self._client,
            self._url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            payload={
                "model": self._model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                "temperature": 0.7,
            },
            sleep=self._sleep,
        )
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ScriptGenerationError("LLM returned no content") from exc


class MockProvider:
    """Deterministic offline provider: structurally valid, grounded, no overlap.

    Uses neutral filler tokens so it needs no language knowledge; it is meant
    for dry runs and tests, not for real episodes.
    """

    name = "mock"

    def __init__(self, profile: ProfileConfig, level: LevelConfig, factsheet: FactSheet):
        self._profile, self._level, self._fs = profile, level, factsheet

    def generate_json(self, system: str, user: str) -> str:
        sections = self._profile.episode.sections
        target = (self._level.target_words_min + self._level.target_words_max) // 2
        per_section = max(target // len(sections), 10)
        facts = self._fs.numbers[:3]
        out_sections = []
        for i, sec in enumerate(sections):
            words = [f"lorem{(i * 7 + j) % 97}" for j in range(per_section)]
            if i == 1 and facts:
                words[: len(facts)] = facts
            out_sections.append({"id": sec.id, "text": " ".join(words)})
        draft = {
            "title": f"[mock] {self._fs.title}",
            "summary": "mock summary line one\nmock summary line two",
            "sections": out_sections,
            "vocabulary": [
                {"term": f"term{i}", "gloss": f"gloss{i}", "example": f"example{i}"}
                for i in range(self._level.min_vocab_items)
            ],
            "redemittel": [f"redemittel{i}" for i in range(self._level.min_redemittel)],
            "comprehension_questions": [
                f"question{i}?" for i in range(self._profile.episode.comprehension_questions)
            ],
        }
        return json.dumps(draft)


def get_provider(
    name: str | None,
    *,
    profile: ProfileConfig,
    level: LevelConfig,
    factsheet: FactSheet,
    client: httpx.Client | None = None,
) -> LLMProvider:
    name = (name or os.getenv(PROVIDER_ENV) or DEFAULT_PROVIDER).lower()
    if name == "mock":
        return MockProvider(profile, level, factsheet)
    # Long read timeout (generation is slow), short connect timeout.
    read_timeout = float(os.getenv("LLM_TIMEOUT_S", "120"))
    client = client or httpx.Client(timeout=httpx.Timeout(read_timeout, connect=15))

    def key(env: str) -> str:
        value = os.getenv(env)
        if not value:
            raise ScriptGenerationError(f"{env} is not set (LLM_PROVIDER={name})")
        return value

    if name == "gemini":
        fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest")
        return GeminiProvider(key("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL", "gemini-flash-latest"), client,
                              fallback_models=[m.strip() for m in fallbacks.split(",") if m.strip()])
    if name == "groq":
        return OpenAICompatibleProvider(
            "groq", "https://api.groq.com/openai/v1", key("GROQ_API_KEY"),
            os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), client,
        )
    if name == "openai":
        return OpenAICompatibleProvider(
            "openai", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), key("OPENAI_API_KEY"),
            os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), client,
        )
    raise ScriptGenerationError(f"unknown LLM provider {name!r} (gemini|groq|openai|mock)")


# --------------------------------------------------------------------------- #
# Prompting
# --------------------------------------------------------------------------- #


def build_prompts(
    profile: ProfileConfig, level: LevelConfig, factsheet: FactSheet, feedback: list[str] | None = None
) -> tuple[str, str]:
    lang = profile.language
    comp = profile.compliance
    sections = profile.episode.sections
    n_sections = len(sections)

    system = f"""You write scripts for spoken {lang.name}-language learning episodes for learners at CEFR level {level.id}.
The output is STUDY MATERIAL for language learners, built around one news story. It is not journalism,
and it must not give legal, financial or medical advice.

Write all learner-facing text in {lang.name} ({lang.locale}), except vocabulary glosses, which are in English.

Level style for {level.id}: {level.style_instructions}

Hard rules:
1. Facts: use ONLY facts from the provided source. Every number and date you write must appear in the
   FACTS list, written exactly as listed there (same digits and separators). Do not convert units,
   round, or compute new numbers. Write numbers you don't need as words or leave them out.
2. Paraphrase: never copy more than {comp.max_verbatim_words - 1} consecutive words from the source. Retell everything
   in your own words, calibrated to level {level.id}.
3. Attribute claims to the source (e.g. "according to {factsheet.source_name or 'the source'}") in the target language.
4. Total spoken words across all sections: {level.target_words_min}–{level.target_words_max} (about 10 minutes of audio).
5. Plain spoken prose only: no markdown, no bullet characters, no URLs, no stage directions.
6. Return ONLY a JSON object with this shape:
{json.dumps(DRAFT_JSON_SHAPE, ensure_ascii=False, indent=2)}
"""

    section_lines = "\n".join(f"  {i + 1}. id={s.id!r} — chapter title {s.label!r}" for i, s in enumerate(sections))
    source_text = (factsheet.source_text or factsheet.summary)[:MAX_SOURCE_CHARS_IN_PROMPT]
    user = f"""Episode structure — return exactly these {n_sections} sections, in this order, using these ids:
{section_lines}

Section guidance:
- First section: frame the topic and announce 3 target words learners should listen for.
- The section focused on the news: the main, source-grounded narration (the longest section).
- The vocabulary/grammar section: present at least {level.min_vocab_items} key items with examples, plus a register or grammar note.
- The context/perspectives section: background, nuance and contrasting viewpoints that are supported by the source.
- Last section: ask {profile.episode.comprehension_questions} listening-comprehension questions and give a short recap prompt.

Also return:
- "vocabulary": at least {level.min_vocab_items} items (term, English gloss, example sentence).
- "redemittel": at least {level.min_redemittel} useful phrases (empty list if 0).
- "comprehension_questions": exactly {profile.episode.comprehension_questions} questions, matching the last section.

SOURCE
Title: {factsheet.title}
Publisher: {factsheet.source_name}
URL: {factsheet.url}
Published: {factsheet.published_at.isoformat() if factsheet.published_at else "unknown"}

FACTS (the only numbers allowed): {json.dumps(factsheet.numbers, ensure_ascii=False)}
DATES (ISO; the only dates allowed): {json.dumps(factsheet.dates)}

SOURCE TEXT (for understanding only — do not copy):
\"\"\"
{source_text}
\"\"\"
"""
    if feedback:
        user += "\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix these problems:\n" + "\n".join(f"- {f}" for f in feedback)
    return system, user


# --------------------------------------------------------------------------- #
# Parsing & structural validation
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_draft(raw: str) -> ScriptDraft:
    text = _FENCE.sub("", raw.strip())
    try:
        return ScriptDraft.model_validate_json(text)
    except ValidationError as exc:
        raise ScriptGenerationError(f"invalid script JSON: {exc.errors()[:3]}") from exc


def structural_issues(profile: ProfileConfig, level: LevelConfig, draft: ScriptDraft) -> list[str]:
    issues = []
    expected = [s.id for s in profile.episode.sections]
    got = [s.id for s in draft.sections]
    if got != expected:
        issues.append(f"sections must be exactly {expected} in order; got {got}")
    if len(draft.vocabulary) < level.min_vocab_items:
        issues.append(f"need at least {level.min_vocab_items} vocabulary items; got {len(draft.vocabulary)}")
    if len(draft.redemittel) < level.min_redemittel:
        issues.append(f"need at least {level.min_redemittel} redemittel; got {len(draft.redemittel)}")
    n_q = profile.episode.comprehension_questions
    if len(draft.comprehension_questions) != n_q:
        issues.append(f"need exactly {n_q} comprehension questions; got {len(draft.comprehension_questions)}")
    words = sum(count_words(s.text) for s in draft.sections)
    if not level.target_words_min <= words <= level.target_words_max:
        issues.append(
            f"spoken word count is {words}; it must be between {level.target_words_min} and {level.target_words_max}"
        )
    return issues


def _to_script(profile: ProfileConfig, level: LevelConfig, fs: FactSheet, draft: ScriptDraft, provider: str, attempts: int) -> BriefingScript:
    labels = {s.id: s.label for s in profile.episode.sections}
    return BriefingScript(
        profile_id=profile.profile_id,
        level_id=level.id,
        language_code=profile.language.code,
        story_hash=fs.story_hash,
        title=draft.title,
        summary=draft.summary,
        sections=[ScriptSection(id=s.id, label=labels.get(s.id, s.id), text=s.text.strip()) for s in draft.sections],
        vocabulary=draft.vocabulary,
        redemittel=draft.redemittel,
        comprehension_questions=draft.comprehension_questions,
        sources=fs.sources,  # never trust the model with source URLs
        llm_provider=provider,
        attempts=attempts,
    )


def generate_script(
    profile: ProfileConfig,
    level_id: str,
    factsheet: FactSheet,
    *,
    provider: LLMProvider | None = None,
    feedback: list[str] | None = None,
    max_attempts: int | None = None,
) -> BriefingScript:
    """Generate a script, retrying with feedback on invalid or off-spec output.

    Returns the last parseable draft even if it still has structural issues;
    ``qa.run_qa`` makes the final, fail-closed decision.
    """
    level = profile.level(level_id)
    if factsheet.profile_id != profile.profile_id:
        raise ScriptGenerationError("factsheet belongs to a different profile")
    provider = provider or get_provider(None, profile=profile, level=level, factsheet=factsheet)
    max_attempts = max_attempts or int(os.getenv("LLM_MAX_ATTEMPTS", "3"))

    notes = list(feedback or [])
    last: ScriptDraft | None = None
    attempt = 0
    for attempt in range(1, max_attempts + 1):
        system, user = build_prompts(profile, level, factsheet, notes or None)
        try:
            draft = parse_draft(provider.generate_json(system, user))
        except LLMUnavailableError:
            raise  # service is down; re-prompting won't help
        except ScriptGenerationError as exc:
            log.warning("attempt %d/%d: %s", attempt, max_attempts, exc)
            notes = [f"Your output was not valid JSON for the required shape: {exc}"]
            continue
        last = draft
        issues = structural_issues(profile, level, draft)
        if not issues:
            break
        log.warning("attempt %d/%d structural issues: %s", attempt, max_attempts, issues)
        notes = issues
    if last is None:
        raise ScriptGenerationError(f"no valid script after {max_attempts} attempts")
    return _to_script(profile, level, factsheet, last, provider.name, attempt)
