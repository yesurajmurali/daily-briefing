"""LLM neutrality check for news overviews.

Finds sentences that judge, take a side or pass on somebody's opinion. Findings
fail QA and are sent back for revision. This lowers the risk of bias; it cannot
prove that a text is free of it, so human review stays required.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, ValidationError

from .config import ProfileConfig
from .factcheck import split_sentences
from .models import BriefingScript
from .qa import QAIssue, QAReport
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, strict_object, strip_fence

log = logging.getLogger(__name__)

_STR = {"type": "string"}
NEUTRALITY_SCHEMA = strict_object(
    findings={"type": "array", "items": strict_object(n={"type": "integer"}, problem=_STR, neutral_version=_STR)},
)

SYSTEM = """You check short news texts for neutrality. They must report only what happened, so that people on every side
of a topic would accept the description. You get numbered sentences.

Report a sentence ONLY if it clearly does one of these:
- passes on an opinion, demand, accusation, threat, praise or reaction of a person, party, government or organisation;
- judges or takes a side, also through a single loaded word (e.g. "brutal", "scandalous", "finally", "regime");
- presents the claim of one party to a conflict or dispute as a fact, without saying who states it;
- adds the writer's own guess about motives, blame or consequences;
- appeals to emotion or dramatises.

Do NOT report: plain statements of events, decisions, dates, places and measured numbers; figures or facts attributed
to an authority or institution ("according to the statistics office"); established names; serious events told
soberly; superlatives, records and comparisons that can be measured ("the largest budget so far", "sharply higher
spending"); the usual words for weather and nature ("heavy rain", "severe storm"); official warning levels ("great avalanche danger");
the plain verb for what was done ("shot down", "destroyed", "rescued"); harmless descriptions ("well-known festival"); the stated purpose of a law, building or
project; decided plans; what an official says about how an event happened, if the speaker is named; ordinary connecting words ("however", "therefore", "finally"); and above all no words that show how certain something
is ("probably", "most likely", "according to initial findings"): they are correct and must stay. If in doubt, do not report it.

For each reported sentence return its number, the problem (short, in English) and "neutral_version": the same sentence
in the original language reduced to the neutral facts with the same certainty as before, or an empty string if it should simply be deleted.

Return ONLY a JSON object: {"findings": [{"n": 1, "problem": "...", "neutral_version": "..."}]}
Use an empty list if everything is neutral."""


class Finding(BaseModel):
    n: int
    problem: str
    neutral_version: str = ""


class _Findings(BaseModel):
    findings: list[Finding]


def check_neutrality(profile: ProfileConfig, script: BriefingScript, provider: LLMProvider, *,
                     max_attempts: int = 3, verified: set[str] | None = None) -> list[tuple[str, Finding]]:
    """Return (sentence, finding) pairs; raises (fail closed) if no valid answer is obtained.

    Sentences in ``verified`` are skipped, and newly accepted ones are added to it.
    """
    verified = set() if verified is None else verified
    news = {s.id for s in profile.episode.sections if s.visual == "story"}  # greeting and exercises are not news
    text = "\n".join([script.title, *(s.text for s in script.sections if s.id in news)])
    sentences = [s for s in dict.fromkeys(split_sentences(text)) if s not in verified]
    if not sentences:
        return []
    user = f"TEXT ({profile.language.name})\n" + "\n".join(f"[{n}] {s}" for n, s in enumerate(sentences, start=1))
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(SYSTEM, user, schema=NEUTRALITY_SCHEMA, temperature=0.0)
            findings = _Findings.model_validate_json(strip_fence(raw)).findings
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            error = exc
            continue
        found = [(sentences[f.n - 1], f) for f in findings if 1 <= f.n <= len(sentences)]
        verified.update(set(sentences) - {s for s, _ in found})
        for sentence, f in found:
            log.warning("not neutral: %r (%s)", sentence, f.problem)
        return found
    raise ScriptGenerationError(f"neutrality check returned no valid answer after {max_attempts} attempts") from error


def apply_findings(report: QAReport, found: list[tuple[str, Finding]]) -> QAReport:
    issues = []
    for sentence, f in found:
        fix = f'replace it with something like "{f.neutral_version}"' if f.neutral_version else "delete it"
        issues.append(QAIssue(code="not_neutral", message=f'Not neutral: "{sentence}" ({f.problem}); {fix}',
                              detail={"quote": sentence, **f.model_dump()}))
    return report.model_copy(update={"issues": report.issues + issues, "passed": report.passed and not issues})
