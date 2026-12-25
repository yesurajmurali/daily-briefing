"""LLM fact check: compare a finished script with the source article.

Rule-based QA only sees whether a number or date occurs in the source. This
second pass looks for wrong connections (right date, wrong event), blurred
responsibility, reversed reasons and invented people or opinions. The script is
sent as numbered sentences in batches, and every sentence needs its own verdict
with evidence, so none can be skipped silently. It reduces such errors but
cannot guarantee there are none; human review stays required.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from .config import ProfileConfig
from .facts import format_date
from .models import BriefingScript, FactSheet, count_words
from .qa import QAIssue, QAReport
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, strict_object, strip_fence

log = logging.getLogger(__name__)

_STR = {"type": "string"}
_VERDICTS = ["supported", "not_about_story", "contradicted", "unsupported"]
CHECK_SCHEMA = strict_object(checks={
    "type": "array",
    "items": strict_object(
        n={"type": "integer"}, evidence=_STR, verdict={"type": "string", "enum": _VERDICTS}, explanation=_STR
    ),
})
# Not after "25.", so dates and ordinals stay in one piece.
_SENTENCE_END = re.compile(r"(?<=[.!?…])(?<!\d\.)\s+")

SYSTEM = """You are a strict fact checker. Compare numbered sentences of a language-learning SCRIPT with its SOURCE article.

Check EVERY numbered sentence on its own. First find the words in the source that support it, then decide:
- "supported": the source says this. Correct paraphrases, summaries and simplifications count as supported.
- "not_about_story": explanations of words or grammar, translations, instructions to the learner, open questions,
  discussion phrases, general example sentences that are not about this story, and statements that the source
  does not mention something.
- "contradicted": the source says something different. Look closely at which date, number, person, nationality
  or place belongs to which event, at reversed reasons, at who did or said what, and at how long
  something lasts (its whole duration is not the time that is left). Also use this when the script states as
  certain what the source calls probable, presumed or claimed, calls something finished that is not, gives another
  official level, rank or grade than the source (e.g. "considerable" for the second-highest warning level), or when the
  source names who is responsible for an act and the script hides it behind a vague word.
- "unsupported": it is about the story, but the source does not say it. This includes invented critics, experts,
  arguments, motives, reactions and consequences, added details or judgements (even a single adjective that
  changes the meaning), and comprehension questions that the source cannot answer.

Return ONLY a JSON object with exactly one entry per numbered sentence, in order:
{"checks": [{"n": <sentence number>, "evidence": "<few words from the source, empty if none>",
"verdict": "<one of the four>", "explanation": "<empty if supported or not_about_story; otherwise what is wrong
and what is correct, short, in English, in your own words>"}]}"""


class Claim(BaseModel):
    quote: str
    verdict: Literal["contradicted", "unsupported"]
    explanation: str


class _Check(BaseModel):
    n: int
    evidence: str = ""  # source wording: used by the model only, never logged or stored
    verdict: Literal["supported", "not_about_story", "contradicted", "unsupported"]
    explanation: str = ""


class _Checks(BaseModel):
    checks: list[_Check]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for line in text.splitlines() for s in _SENTENCE_END.split(line) if s.strip()]


def batches(sentences: list[str], max_words: int) -> list[list[tuple[int, str]]]:
    """Group numbered sentences into batches of at most ``max_words`` words."""
    out: list[list[tuple[int, str]]] = []
    size = 0
    for n, sentence in enumerate(sentences, start=1):
        words = count_words(sentence)
        if not out or size + words > max_words:
            out.append([])
            size = 0
        out[-1].append((n, sentence))
        size += words
    return out


def build_user_prompt(profile: ProfileConfig, fs: FactSheet, batch: list[tuple[int, str]]) -> str:
    published = format_date(profile.language, fs.published_at.date().isoformat()) if fs.published_at else "unknown"
    lines = "\n".join(f"[{n}] {sentence}" for n, sentence in batch)
    return f"""SOURCE
Title: {fs.title}
Publisher: {fs.source_name}
Published: {published}
\"\"\"
{fs.summary}
{fs.source_text}
\"\"\"

SCRIPT ({len(batch)} sentences to check)
{lines}
"""


def _check_batch(provider: LLMProvider, user: str, batch: list[tuple[int, str]], max_attempts: int) -> list[Claim]:
    sentences = dict(batch)
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(SYSTEM, user, schema=CHECK_SCHEMA, temperature=0.0)
            checks = {c.n: c for c in _Checks.model_validate_json(strip_fence(raw)).checks}
            missing = sorted(set(sentences) - set(checks))
            if missing:
                raise ScriptGenerationError(f"no verdict for sentences {missing}")
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            log.warning("invalid fact-check answer: %s", type(exc).__name__ if isinstance(exc, ValidationError) else exc)
            error = exc
            continue
        return [
            Claim(quote=sentences[n], verdict=c.verdict, explanation=c.explanation)
            for n, c in sorted(checks.items())
            if n in sentences and c.verdict in ("contradicted", "unsupported")
        ]
    raise ScriptGenerationError(f"fact check returned no valid answer after {max_attempts} attempts") from error


def check_facts(
    profile: ProfileConfig, fs: FactSheet, script: BriefingScript, provider: LLMProvider, *, max_attempts: int = 3,
    verified: set[str] | None = None,
) -> list[Claim]:
    """Return unsupported claims; raises (fail closed) if no valid answer is obtained.

    Sentences in ``verified`` are skipped, and newly supported ones are added to it.
    """
    claims: list[Claim] = []
    verified = set() if verified is None else verified
    sentences = [s for s in dict.fromkeys(split_sentences(script.all_text())) if s not in verified]
    todo = batches(sentences, profile.qa.fact_check_batch_words)
    for i, batch in enumerate(todo, start=1):
        log.info("fact check %d/%d (%d sentences)", i, len(todo), len(batch))
        claims += _check_batch(provider, build_user_prompt(profile, fs, batch), batch, max_attempts)
    verified.update(set(sentences) - {c.quote for c in claims})
    for c in claims:
        log.warning("fact check: %s: %r (%s)", c.verdict, c.quote, c.explanation)
    return claims


def check_statements(
    profile: ProfileConfig, fs: FactSheet, statements: list[str], provider: LLMProvider, *, max_attempts: int = 2
) -> list[Claim]:
    """Fact-check single lines (e.g. headlines) against ``fs``."""
    batch = list(enumerate(statements, start=1))
    return _check_batch(provider, build_user_prompt(profile, fs, batch), batch, max_attempts)


def apply_claims(report: QAReport, claims: list[Claim]) -> QAReport:
    """Fail the report for every unsupported claim."""
    issues = [
        QAIssue(code="unsupported_claim", message=f'{c.verdict}: "{c.quote}" ({c.explanation})', detail=c.model_dump())
        for c in claims
    ]
    return report.model_copy(update={"issues": report.issues + issues, "passed": report.passed and not issues})
