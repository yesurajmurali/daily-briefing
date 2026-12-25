"""LLM proofreading: fix language mistakes and find unanswerable questions.

The model returns small corrections instead of a new text, so it cannot
rewrite the episode. Corrections that touch a number are ignored, and the
caller runs QA and the fact check on the corrected script afterwards.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from .config import ProfileConfig
from .models import BriefingScript
from .qa import QAIssue, QAReport
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, strict_object, strip_fence

log = logging.getLogger(__name__)

_STR = {"type": "string"}
PROOFREAD_SCHEMA = strict_object(
    corrections={"type": "array", "items": strict_object(wrong=_STR, right=_STR, reason=_STR)},
    unanswerable={"type": "array", "items": strict_object(question=_STR, reason=_STR)},
)


class Correction(BaseModel):
    wrong: str
    right: str
    reason: str = ""


class UnanswerableQuestion(BaseModel):
    question: str
    reason: str = ""


class Proofreading(BaseModel):
    corrections: list[Correction]
    unanswerable: list[UnanswerableQuestion]


def build_prompts(profile: ProfileConfig, script: BriefingScript) -> tuple[str, str]:
    lang = profile.language
    spelling = f"\nSpelling standard: {lang.spelling_note}" if lang.spelling_note else ""
    system = f"""You are a professional {lang.name} ({lang.locale}) proofreader for learning material at CEFR level {script.level_id}.
Learners copy what they read, so the {lang.name} must be flawless.{spelling}

1. "corrections": list every real mistake: spelling, inflection, gender, case, agreement, verb forms, word order,
   punctuation, words that do not exist, and expressions no native speaker would use here.
   - "wrong": the exact words from the text, as short as possible but unique (usually 2 to 8 words).
   - "right": the same words, corrected. Change nothing else: keep the meaning, all facts, names, numbers and dates.
   - Do not list matters of taste and do not list text that is already correct. English glosses are intended.
2. "unanswerable": list each comprehension question whose answer is not stated in the spoken text of the episode.

Return ONLY a JSON object: {{"corrections": [{{"wrong": "...", "right": "...", "reason": "<short, in English>"}}],
"unanswerable": [{{"question": "<exact question>", "reason": "<short, in English>"}}]}}
Use empty lists if there is nothing to report."""
    sections = "\n\n".join(f"[{s.label}]\n{s.text}" for s in script.sections)
    vocabulary = "\n".join(f"{v.term} | {v.gloss} | {v.example}" for v in script.vocabulary)
    user = f"""TITLE
{script.title}

SUMMARY
{script.summary}

SPOKEN TEXT
{sections}

VOCABULARY (term | English gloss | example)
{vocabulary}

USEFUL PHRASES
{chr(10).join(script.redemittel)}

COMPREHENSION QUESTIONS
{chr(10).join(script.comprehension_questions)}
"""
    return system, user


def map_text(script: BriefingScript, fn: Callable[[str], str]) -> BriefingScript:
    """Apply ``fn`` to every target-language string (not to glosses, labels or sources)."""
    return script.model_copy(update={
        "title": fn(script.title),
        "summary": fn(script.summary),
        "sections": [s.model_copy(update={"text": fn(s.text)}) for s in script.sections],
        "vocabulary": [v.model_copy(update={"term": fn(v.term), "example": fn(v.example)}) for v in script.vocabulary],
        "redemittel": [fn(r) for r in script.redemittel],
        "comprehension_questions": [fn(q) for q in script.comprehension_questions],
    })


def apply_corrections(script: BriefingScript, corrections: list[Correction]) -> tuple[BriefingScript, list[Correction]]:
    """Apply whole-word corrections; return the new script and those that were used."""
    applied: list[Correction] = []
    for c in corrections:
        wrong, right = c.wrong.strip(), c.right.strip()
        if not wrong or not right or wrong == right:
            continue
        if re.findall(r"\d+", wrong) != re.findall(r"\d+", right):
            log.warning("proofreading: ignored, changes a number: %r -> %r", wrong, right)
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(wrong)}(?!\w)")
        changed = map_text(script, lambda text: pattern.sub(lambda _: right, text))
        if changed == script:
            log.warning("proofreading: ignored, not found in the script: %r", wrong)
            continue
        log.info("proofreading: %r -> %r (%s)", wrong, right, c.reason)
        script = changed
        applied.append(c)
    return script, applied


def proofread(
    profile: ProfileConfig, script: BriefingScript, provider: LLMProvider, *, max_attempts: int = 2
) -> tuple[BriefingScript, Proofreading]:
    """Return the corrected script and what was done; raises if no valid answer is obtained."""
    system, user = build_prompts(profile, script)
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(system, user, schema=PROOFREAD_SCHEMA, temperature=0.0)
            result = Proofreading.model_validate_json(strip_fence(raw))
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            log.warning("invalid proofreading answer: %s", exc)
            error = exc
            continue
        corrected, applied = apply_corrections(script, result.corrections)
        for q in result.unanswerable:
            log.warning("proofreading: unanswerable question: %r (%s)", q.question, q.reason)
        return corrected, Proofreading(corrections=applied, unanswerable=result.unanswerable)
    raise ScriptGenerationError(f"proofreading returned no valid answer after {max_attempts} attempts") from error


def apply_unanswerable(report: QAReport, result: Proofreading) -> QAReport:
    """Fail the report for every question the episode does not answer."""
    issues = [
        QAIssue(code="unanswerable_question", detail=q.model_dump(),
                message=f'replace this question in the last section and in "comprehension_questions", '
                        f'the episode does not answer it: "{q.question}" ({q.reason})')
        for q in result.unanswerable
    ]
    return report.model_copy(update={"issues": report.issues + issues, "passed": report.passed and not issues})
