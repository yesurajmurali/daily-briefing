"""Level-branched learning-episode scripts via a provider-agnostic LLM layer.

Prompts are assembled from the profile (language, level style, sections,
word targets, compliance limits); nothing language-specific is hardcoded.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import threading
import time
from typing import Callable, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from .config import LevelConfig, ProfileConfig
from .facts import format_date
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


class QuotaExhaustedError(LLMUnavailableError):
    """A daily (or otherwise long) quota is used up; retrying today is pointless."""


MAX_RETRY_WAIT_S = 60.0
_LONG_QUOTA = re.compile(r"per ?day|insufficient_quota", re.IGNORECASE)
_RETRY_DELAY = re.compile(r'"retryDelay":\s*"([\d.]+)s"')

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


def strict_object(**properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": _STR}
# The same shape as a strict JSON Schema, for APIs with structured outputs.
DRAFT_JSON_SCHEMA = strict_object(
    title=_STR,
    summary=_STR,
    sections={"type": "array", "items": strict_object(id=_STR, text=_STR)},
    vocabulary={"type": "array", "items": strict_object(term=_STR, gloss=_STR, example=_STR)},
    redemittel=_STR_LIST,
    comprehension_questions=_STR_LIST,
)


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #


class LLMProvider(Protocol):
    name: str

    def generate_json(
        self, system: str, user: str, *, schema: dict | None = None, temperature: float = 0.7
    ) -> str: ...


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
        if _quota_exhausted(response):
            raise QuotaExhaustedError(f"LLM quota exhausted: {_error_message(response)}", response.status_code)
        if response.status_code in TRANSIENT_STATUSES and attempt < retries:
            delay = min(_suggested_wait(response) or 2 ** (attempt + 2) + random.uniform(0, 1), MAX_RETRY_WAIT_S)
            log.warning("LLM HTTP %s, retrying in %.0fs (%d/%d)", response.status_code, delay, attempt + 1, retries)
            sleep(delay)
            continue
        if response.status_code == 400 and "json_validate_failed" in response.text:
            raise ScriptGenerationError("the model did not produce valid JSON")  # content problem: re-prompt
        if response.is_error:
            raise LLMUnavailableError(f"LLM HTTP {response.status_code}: {_error_message(response)}",
                                      response.status_code)
        return response.json()
    raise LLMUnavailableError("LLM retries exhausted")  # pragma: no cover


def _suggested_wait(response: httpx.Response) -> float | None:
    """Seconds the service asks us to wait: Retry-After header or Google's RetryInfo."""
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        match = _RETRY_DELAY.search(response.text)
        return float(match.group(1)) if match else None


def _quota_exhausted(response: httpx.Response) -> bool:
    if response.status_code != 429:
        return False
    return bool(_LONG_QUOTA.search(response.text)) or (_suggested_wait(response) or 0) > 5 * MAX_RETRY_WAIT_S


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
    """Gemini with fallback models.

    A model that failed is tried last on later calls, and a model whose daily
    quota is used up is skipped for the rest of the process (all levels).
    """

    name = "gemini"
    exhausted: set[tuple[str, str]] = set()  # (api_key, model)
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str, client: httpx.Client, *, fallback_models: list[str] | None = None,
                 sleep=time.sleep):
        self._api_key, self._model, self._client, self._sleep = api_key, model, client, sleep
        self._models = [model] + [m for m in (fallback_models or []) if m and m != model]

    def generate_json(self, system: str, user: str, *, schema: dict | None = None, temperature: float = 0.7) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": temperature,
                                 **({"responseJsonSchema": schema} if schema else {})},
        }
        candidates = [m for m in self._models if (self._api_key, m) not in self.exhausted]
        if not candidates:
            raise QuotaExhaustedError(f"quota exhausted for all Gemini models: {', '.join(self._models)}", 429)
        for i, model in enumerate(candidates):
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
                if isinstance(exc, QuotaExhaustedError):
                    self.exhausted.add((self._api_key, model))
                transient = exc.status_code is None or exc.status_code in TRANSIENT_STATUSES
                if transient:
                    self._models.remove(model)
                    self._models.append(model)
                if transient and i + 1 < len(candidates):
                    log.warning("Gemini model %s unavailable (%s); falling back to %s", model, exc, candidates[i + 1])
                    continue
                raise
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError) as exc:
            reason = data.get("promptFeedback") or data.get("candidates", [{}])[0].get("finishReason")
            raise ScriptGenerationError(f"Gemini returned no content ({reason})") from exc


class OpenAICompatibleProvider:
    """OpenAI Chat Completions API; also used for Groq's compatible endpoint.

    Asks for structured output and falls back to plain JSON mode for models
    that don't support it. ``reasoning_effort`` is sent only when set, because
    non-reasoning models reject it.
    """

    def __init__(self, name: str, base_url: str, api_key: str, model: str, client: httpx.Client, *,
                 reasoning_effort: str | None = None, sleep=time.sleep):
        self.name = name
        self._reasoning_effort = reasoning_effort
        self._structured = True
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key, self._model, self._client, self._sleep = api_key, model, client, sleep

    def generate_json(self, system: str, user: str, *, schema: dict | None = None, temperature: float = 0.7) -> str:
        try:
            data = self._request(system, user, schema or DRAFT_JSON_SCHEMA, temperature)
        except LLMUnavailableError as exc:
            if not (self._structured and exc.status_code == 400 and "json_schema" in str(exc)):
                raise
            log.warning("%s does not support structured output; using JSON mode", self._model)
            self._structured = False
            data = self._request(system, user, schema or DRAFT_JSON_SCHEMA, temperature)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ScriptGenerationError("LLM returned no content") from exc

    def _request(self, system: str, user: str, schema: dict, temperature: float) -> dict:
        payload = {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": (
                {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
                if self._structured else {"type": "json_object"}
            ),
            "temperature": temperature,
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        return _post_with_retry(self._client, self._url, headers={"Authorization": f"Bearer {self._api_key}"},
                                payload=payload, sleep=self._sleep)


class MockProvider:
    """Deterministic offline provider: structurally valid, grounded, no overlap.

    Uses neutral filler tokens so it needs no language knowledge; it is meant
    for dry runs and tests, not for real episodes.
    """

    name = "mock"

    def __init__(self, profile: ProfileConfig, level: LevelConfig, factsheet: FactSheet):
        self._profile, self._level, self._fs = profile, level, factsheet

    def generate_json(self, system: str, user: str, *, schema: dict | None = None, temperature: float = 0.7) -> str:
        if schema and "checks" in schema["properties"]:  # fact check: everything is supported
            numbers = re.findall(r"^\[(\d+)\]", user, re.MULTILINE)
            return json.dumps({"checks": [{"n": int(n), "verdict": "supported"} for n in numbers]})
        if schema and "corrections" in schema["properties"]:  # proofreading: nothing to correct
            return json.dumps({"corrections": [], "unanswerable": []})
        if schema and "findings" in schema["properties"]:  # neutrality: nothing to report
            return json.dumps({"findings": []})
        if schema and "translations" in schema["properties"]:
            lines = re.findall(r"^\[(\d+)\] (.*)", user, re.MULTILINE)
            return json.dumps({"translations": [{"n": int(n), "text": f"EN {text}"} for n, text in lines]})
        if schema and "story_text" in schema["properties"]:
            return json.dumps({"story_text": " ".join(f"lorem{j % 40}" for j in range(self._profile.episode.digest.story_words))})
        if schema and "words" in schema["properties"]:
            return json.dumps({
                "title": "mock overview", "grammar_note": "mock note", "redemittel": [f"redemittel{i}" for i in range(9)],
                "words": [{"term": f"term{i}", "gloss": "gloss", "explanation": f"term{i} explanation", "example": f"term{i} example"}
                          for i in range(self._level.min_vocab_items)],
                "questions": [{"question": f"question{i}?", "answer": user.rsplit("\n", 1)[-1].split()[i].strip(".")}
                              for i in range(self._profile.episode.comprehension_questions)]})
        if schema and "headlines" in schema["properties"]:
            numbers = re.findall(r"^\[(\d+)\]", user, re.MULTILINE)
            return json.dumps({"headlines": [{"n": int(n), "text": f"headline {chr(96 + int(n))}"} for n in numbers]})
        if schema and "verdicts" in schema["properties"]:  # story screening: everything is suitable
            numbers = re.findall(r"^\[(\d+)\]", user, re.MULTILINE)
            return json.dumps({"verdicts": [{"n": int(n), "explanation": "", "violates": [], "serious": False} for n in numbers]})
        if schema and "stories" in schema["properties"]:  # story selection: the first items, one topic each
            numbers = re.findall(r"^\[(\d+)\]", user, re.MULTILINE)
            return json.dumps({"stories": [{"items": [int(n)], "category": f"topic{n}", "headline": f"headline {n}",
                                            "reason": ""} for n in numbers]})
        if schema and "scenes" in schema["properties"]:  # scene planning: generic pictures are used
            return json.dumps({"scenes": []})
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
    factsheet: FactSheet | None = None,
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
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), client,
            reasoning_effort=os.getenv("GROQ_REASONING_EFFORT") or None,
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


def section_word_targets(profile: ProfileConfig, level: LevelConfig) -> dict[str, int]:
    """Split the middle of the level's word range across sections by weight."""
    total = (level.target_words_min + level.target_words_max) / 2
    weights = {s.id: s.weight for s in profile.episode.sections}
    return {sid: round(total * w / sum(weights.values())) for sid, w in weights.items()}


def _length_plan(targets: dict[str, int], current: dict[str, int]) -> str:
    """Concrete instructions per section: models follow "add 4 sentences" better than a total."""
    missing = sum(targets.values()) - sum(current.get(sid, 0) for sid in targets)
    gaps = {sid: max(n - current.get(sid, 0), 0) for sid, n in targets.items()}
    scale = missing / sum(gaps.values()) if missing > 0 else 0
    lines = []
    for sid in targets:
        words = round(gaps[sid] * scale)
        plan = f"add {math.ceil(words / 12)} new sentences (about {words} words)" if words >= 10 else "keep this length"
        lines.append(f"- {sid}: now {current.get(sid, 0)} words, {plan}")
    return "\n".join(lines)


def _revision_prompt(targets: dict[str, int], previous: ScriptDraft, feedback: list[str]) -> str:
    ideas = ("explain terms and expressions in simpler words, give more example sentences, recap, and use facts from the "
             "source that are still missing")
    current = {s.id: count_words(s.text) for s in previous.sections}
    lengths = _length_plan(targets, current)
    problems = "\n".join(f"- {f}" for f in feedback)
    return f"""
REVISE THIS DRAFT. Do not start over: keep what is good, fix the problems below, and return the complete
JSON object again with every section written out in full.

Problems to fix:
{problems}

Section lengths ({sum(current.values())} words now, {sum(targets.values())} wanted):
{lengths}
Do not shorten any section while fixing problems, unless the script is too long. For new sentences: {ideas}. Never add facts, numbers, dates, people
or opinions that are not in the source.

DRAFT:
{previous.model_dump_json(indent=1)}
"""


_SINGLE_LENGTH = """Reach this length by teaching language, not by adding claims about the news: restate a difficult point in
   simpler words, explain expressions where they occur, give example sentences, contrast formal and everyday
   phrasing, and recap."""


def _single_guidance(profile: ProfileConfig, level: LevelConfig) -> str:
    return f"""- First section: frame the topic and announce 3 target words learners should listen for.
- The section focused on the news: the main, source-grounded narration (the longest section).
- The vocabulary/grammar section: present at least {level.min_vocab_items} key items with examples, plus a register or grammar note.
- The context/perspectives section: background and viewpoints that are in the source, who holds them, and how
  the source words them; then help learners to talk about the topic (useful phrases, questions to think about).
- Last section: ask {profile.episode.comprehension_questions} listening-comprehension questions and give a short recap prompt."""


def build_prompts(
    profile: ProfileConfig,
    level: LevelConfig,
    factsheet: FactSheet,
    feedback: list[str] | None = None,
    previous: ScriptDraft | None = None,
) -> tuple[str, str]:
    lang = profile.language
    comp = profile.compliance
    sections = profile.episode.sections
    n_sections = len(sections)

    spelling = f"Spelling standard: {lang.spelling_note}\n\n" if lang.spelling_note else ""
    system = f"""You write scripts for spoken {lang.name}-language learning episodes for learners at CEFR level {level.id}.
The output is STUDY MATERIAL for language learners, built around one news story. It is not journalism,
and it must not give legal, financial or medical advice.

Write all learner-facing text in {lang.name} ({lang.locale}), except vocabulary glosses, which are in English.

{spelling}Level style for {level.id}: {level.style_instructions}

Hard rules:
1. Facts: use ONLY facts from the provided source. Every number and date you write must appear in the
   FACTS or DATES list, written exactly as listed there (same digits, separators and date format). Do not convert units,
   round, or compute new numbers. Write numbers you don't need as words or leave them out.
2. Paraphrase: never copy more than {comp.max_verbatim_words // 2} consecutive words from the source. Retell everything
   in your own words, calibrated to level {level.id}.
3. Attribute claims to the source (e.g. "according to {factsheet.source_name or 'the source'}") in the target language,
   but vary the wording and name the publisher only a few times in the whole episode.
   Report only viewpoints that the source contains. If it has no opposing view, discuss open questions and
   say that the source does not mention one; never invent critics, experts, supporters or their arguments.
   Never speculate about motives, reactions or consequences. With every date, number and name, state exactly
   the event the source connects it with. Keep who did what: if the source names who is responsible for an
   act or a statement, name them too, and add no judgement or detail of your own.
4. Total spoken words across all sections: {level.target_words_min}–{level.target_words_max} (about {round(level.target_words_max / 130)} minutes of audio).
   {_SINGLE_LENGTH}
5. Plain spoken prose only: no markdown, no bullet characters, no URLs, no stage directions.
6. Return ONLY a JSON object with this shape:
{json.dumps(DRAFT_JSON_SHAPE, ensure_ascii=False, indent=2)}
"""

    targets = section_word_targets(profile, level)
    section_lines = "\n".join(
        f"  {i + 1}. id={s.id!r} — chapter title {s.label!r} — about {targets[s.id]} words" for i, s in enumerate(sections)
    )
    published = format_date(lang, factsheet.published_at.date().isoformat()) if factsheet.published_at else "unknown"
    dates = json.dumps([format_date(lang, d) for d in factsheet.dates], ensure_ascii=False)
    source_text = (factsheet.source_text or factsheet.summary)[:MAX_SOURCE_CHARS_IN_PROMPT]
    user = f"""Episode structure — return exactly these {n_sections} sections, in this order, using these ids:
{section_lines}

Section guidance:
{_single_guidance(profile, level)}

Also return:
- "vocabulary": at least {level.min_vocab_items} items (term, English gloss, example sentence).
- "redemittel": at least {level.min_redemittel} useful phrases (empty list if 0).
- "comprehension_questions": exactly {profile.episode.comprehension_questions} questions, matching the last section.

SOURCE
Title: {factsheet.title}
Publisher: {factsheet.source_name}
URL: {factsheet.url}
Published: {published}

FACTS (the only numbers allowed): {json.dumps(factsheet.numbers, ensure_ascii=False)}
DATES (the only dates allowed): {dates}

SOURCE TEXT (for understanding only — do not copy):
\"\"\"
{source_text}
\"\"\"
"""
    if previous:
        user += _revision_prompt(targets, previous, feedback or [])
    elif feedback:
        user += "\nYOUR PREVIOUS ATTEMPT WAS REJECTED. Fix these problems:\n" + "\n".join(f"- {f}" for f in feedback)
    return system, user


# --------------------------------------------------------------------------- #
# Parsing & structural validation
# --------------------------------------------------------------------------- #

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def strip_fence(raw: str) -> str:
    return _FENCE.sub("", raw.strip())


def parse_draft(raw: str) -> ScriptDraft:
    text = strip_fence(raw)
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


def fix_spelling(profile: ProfileConfig, text: str) -> str:
    for fix in profile.language.spelling_fixes:
        text = re.sub(fix.pattern, fix.replace, text)
    return text


def _word_gap(level: LevelConfig, draft: ScriptDraft) -> int:
    """How many words the draft is outside the level's range."""
    words = sum(count_words(s.text) for s in draft.sections)
    return max(level.target_words_min - words, words - level.target_words_max, 0)


def _to_draft(script: BriefingScript) -> ScriptDraft:
    return ScriptDraft(
        title=script.title,
        summary=script.summary,
        sections=[DraftSection(id=s.id, text=s.text) for s in script.sections],
        vocabulary=script.vocabulary,
        redemittel=script.redemittel,
        comprehension_questions=script.comprehension_questions,
    )


def _to_script(profile: ProfileConfig, level: LevelConfig, fs: FactSheet, draft: ScriptDraft, provider: str, attempts: int) -> BriefingScript:
    labels = {s.id: s.label for s in profile.episode.sections}

    def fix(text: str) -> str:
        return fix_spelling(profile, text)

    return BriefingScript(
        profile_id=profile.profile_id,
        level_id=level.id,
        language_code=profile.language.code,
        story_hash=fs.story_hash,
        title=fix(draft.title),
        summary=fix(draft.summary),
        sections=[ScriptSection(id=s.id, label=labels.get(s.id, s.id), text=fix(s.text.strip())) for s in draft.sections],
        vocabulary=[VocabItem(term=fix(v.term), gloss=v.gloss, example=fix(v.example)) for v in draft.vocabulary],
        redemittel=[fix(r) for r in draft.redemittel],
        comprehension_questions=[fix(q) for q in draft.comprehension_questions],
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
    previous: BriefingScript | None = None,
    max_attempts: int | None = None,
) -> BriefingScript:
    """Generate a script, revising the best draft so far while it is off-spec.

    ``previous`` + ``feedback`` revise an earlier script (e.g. after failed QA).
    Returns the best parseable draft even if it still has structural issues;
    ``qa.run_qa`` makes the final, fail-closed decision.
    """
    level = profile.level(level_id)
    if factsheet.profile_id != profile.profile_id:
        raise ScriptGenerationError("factsheet belongs to a different profile")
    provider = provider or get_provider(None, profile=profile, level=level, factsheet=factsheet)
    max_attempts = max_attempts or int(os.getenv("LLM_MAX_ATTEMPTS", "3"))

    qa_notes = list(feedback or [])
    notes = qa_notes
    base = _to_draft(previous) if previous else None
    best: tuple[tuple[int, int], ScriptDraft] | None = None
    attempt = 0
    for attempt in range(1, max_attempts + 1):
        system, user = build_prompts(profile, level, factsheet, notes or None, base)
        try:
            draft = parse_draft(provider.generate_json(system, user))
        except LLMUnavailableError:
            raise  # service is down; re-prompting won't help
        except ScriptGenerationError as exc:
            log.warning("attempt %d/%d: %s", attempt, max_attempts, exc)
            invalid = f"Your output was not valid JSON for the required shape: {exc}"
            notes = [invalid, *(n for n in notes if not n.startswith("Your output was not valid JSON"))]
            continue
        issues = structural_issues(profile, level, draft)
        score = (len(issues), _word_gap(level, draft))
        if best is None or score < best[0]:
            best, base = (score, draft), draft
            notes = issues + qa_notes
        if not issues:
            break
        log.warning("attempt %d/%d structural issues: %s", attempt, max_attempts, issues)
    if best is None:
        raise ScriptGenerationError(f"no valid script after {max_attempts} attempts")
    return _to_script(profile, level, factsheet, best[1], provider.name, attempt)
