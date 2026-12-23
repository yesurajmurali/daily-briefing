"""LLM fact check: compare a finished script with the source article.

Rule-based QA only sees whether a number or date occurs in the source. This
second pass looks for wrong connections (right date, wrong event), reversed
reasons and invented people or opinions. It reduces such errors but cannot
guarantee there are none; human review stays required.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, ValidationError

from .config import ProfileConfig
from .facts import format_date
from .models import BriefingScript, FactSheet
from .qa import QAIssue, QAReport
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, strip_fence, strict_object

log = logging.getLogger(__name__)

_STR = {"type": "string"}
CLAIMS_SCHEMA = strict_object(claims={
    "type": "array",
    "items": strict_object(
        quote=_STR, verdict={"type": "string", "enum": ["contradicted", "unsupported"]}, explanation=_STR
    ),
})

SYSTEM = """You are a strict fact checker. Compare a language-learning SCRIPT with its SOURCE article.

Check every statement the script makes about the news story, including the title, summary, example sentences
and questions. Report a statement if it is:
- "contradicted": the source says something different. Look closely at which date, number, person or place
  belongs to which event, at reversed reasons, and at who said or did what.
- "unsupported": the source does not say it. This includes invented critics, experts, supporters, arguments,
  motives, reactions and consequences, and questions that the source cannot answer.

Do NOT report:
- correct paraphrases, summaries or simplifications of the source;
- explanations of words and grammar, translations, and instructions to the learner;
- general example sentences that are not about the story;
- open questions that are clearly presented as open, or statements that the source does not mention something.

Return ONLY a JSON object: {"claims": [{"quote": "<exact words from the script>",
"verdict": "contradicted" or "unsupported", "explanation": "<short, in English, in your own words>"}]}
Return {"claims": []} if everything is supported."""


class Claim(BaseModel):
    quote: str
    verdict: Literal["contradicted", "unsupported"]
    explanation: str


class _Claims(BaseModel):
    claims: list[Claim]


def build_user_prompt(profile: ProfileConfig, fs: FactSheet, script: BriefingScript) -> str:
    published = format_date(profile.language, fs.published_at.date().isoformat()) if fs.published_at else "unknown"
    return f"""SOURCE
Title: {fs.title}
Publisher: {fs.source_name}
Published: {published}
\"\"\"
{fs.summary}
{fs.source_text}
\"\"\"

SCRIPT
\"\"\"
{script.all_text()}
\"\"\"
"""


def check_facts(
    profile: ProfileConfig, fs: FactSheet, script: BriefingScript, provider: LLMProvider, *, max_attempts: int = 2
) -> list[Claim]:
    """Return unsupported claims; raises (fail closed) if no valid answer is obtained."""
    user = build_user_prompt(profile, fs, script)
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(SYSTEM, user, schema=CLAIMS_SCHEMA, temperature=0.0)
            claims = _Claims.model_validate_json(strip_fence(raw)).claims
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            log.warning("invalid fact-check answer: %s", exc)
            error = exc
            continue
        for c in claims:
            log.warning("fact check: %s: %r (%s)", c.verdict, c.quote, c.explanation)
        return claims
    raise ScriptGenerationError(f"fact check returned no valid answer after {max_attempts} attempts") from error


def apply_claims(report: QAReport, claims: list[Claim]) -> QAReport:
    """Fail the report for every unsupported claim."""
    issues = [
        QAIssue(code="unsupported_claim", message=f'{c.verdict}: "{c.quote}" ({c.explanation})', detail=c.model_dump())
        for c in claims
    ]
    return report.model_copy(update={"issues": report.issues + issues, "passed": report.passed and not issues})
