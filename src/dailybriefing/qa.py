"""Fail-closed QA: grounding, source overlap, structure, and risk quarantine.

All thresholds come from ``profile.compliance`` and ``profile.qa``.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from .config import ProfileConfig
from .facts import extractor_for, parse_iso_date
from .ingest import canonical_url
from .models import BriefingScript, FactSheet

_TOKEN = re.compile(r"\w+", re.UNICODE)


class QAIssue(BaseModel):
    code: str
    message: str
    detail: dict = Field(default_factory=dict)


class RiskAssessment(BaseModel):
    risk_level: Literal["low", "high"]
    matched_terms: list[str] = Field(default_factory=list)
    quarantine_action: Literal["none", "private", "skip"] = "none"


class QAReport(BaseModel):
    profile_id: str
    level_id: str
    story_hash: str
    passed: bool
    issues: list[QAIssue] = Field(default_factory=list)
    word_count: int
    overlap_ratio: float
    longest_verbatim_run: int
    ungrounded_numbers: list[str] = Field(default_factory=list)
    ungrounded_dates: list[str] = Field(default_factory=list)
    risk: RiskAssessment

    def summary(self) -> str:
        state = "PASS" if self.passed else "FAIL"
        codes = ", ".join(sorted({i.code for i in self.issues})) or "-"
        return (
            f"{state} [{self.profile_id}/{self.level_id}] words={self.word_count} "
            f"overlap={self.overlap_ratio:.3f} verbatim={self.longest_verbatim_run} "
            f"risk={self.risk.risk_level}/{self.risk.quarantine_action} issues={codes}"
        )


# --------------------------------------------------------------------------- #
# Grounding
# --------------------------------------------------------------------------- #


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def check_grounding(profile: ProfileConfig, fs: FactSheet, script: BriefingScript) -> tuple[list[str], list[str]]:
    """Return (ungrounded_numbers, ungrounded_dates) found in the script."""
    extractor = extractor_for(profile.language)
    extraction = extractor.extract(script.all_text())
    allow_max = profile.qa.small_integer_allowlist_max

    fact_values = list(fs.number_values)
    fact_dates = [parse_iso_date(d) for d in fs.dates]
    # A grounded date also grounds its year on its own ("im Jahr 2025").
    # Day/month are deliberately NOT added: that would ground any number 1-31.
    fact_values += [float(year) for year, _, _ in fact_dates if year is not None]

    bad_numbers: list[str] = []
    for n in extraction.numbers:
        if n.value.is_integer() and 0 <= n.value <= allow_max:
            continue
        if not any(_close(n.value, v) for v in fact_values) and n.raw not in bad_numbers:
            bad_numbers.append(n.raw)

    bad_dates: list[str] = []
    for d in extraction.dates:
        ok = any(
            month == d.month and day == d.day and (d.year is None or year is None or year == d.year)
            for year, month, day in fact_dates
        )
        if not ok and d.raw not in bad_dates:
            bad_dates.append(d.raw)
    return bad_numbers, bad_dates


# --------------------------------------------------------------------------- #
# Overlap
# --------------------------------------------------------------------------- #


def _tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(unicodedata.normalize("NFKC", text))]


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def overlap_ratio(script_text: str, source_text: str, n: int) -> float:
    """Share of the script's word n-grams that also occur in the source."""
    script_grams = _ngrams(_tokens(script_text), n)
    if not script_grams:
        return 0.0
    return len(script_grams & _ngrams(_tokens(source_text), n)) / len(script_grams)


def longest_verbatim_run(script_text: str, source_text: str) -> tuple[int, str]:
    """Longest run of consecutive script words that appears verbatim in the source.

    "Some shared L-gram exists" is monotone in L, so binary-search L over
    n-gram sets: O((n + m) log n) instead of O(n * m).
    """
    s, src = _tokens(script_text), _tokens(source_text)
    if not s or not src:
        return 0, ""

    def shared(length: int) -> tuple[str, ...] | None:
        source_grams = _ngrams(src, length)
        for i in range(len(s) - length + 1):
            gram = tuple(s[i : i + length])
            if gram in source_grams:
                return gram
        return None

    lo, hi, best = 1, min(len(s), len(src)), None
    while lo <= hi:
        mid = (lo + hi) // 2
        gram = shared(mid)
        if gram:
            best, lo = gram, mid + 1
        else:
            hi = mid - 1
    return (len(best), " ".join(best)) if best else (0, "")


def copied_passages(script_text: str, source_text: str, min_words: int) -> list[str]:
    """Every script passage of at least ``min_words`` words found verbatim in the source, longest first."""
    s = _tokens(script_text)
    source_grams = _ngrams(_tokens(source_text), min_words)
    spans: list[list[int]] = []
    for i in range(len(s) - min_words + 1):
        if tuple(s[i : i + min_words]) not in source_grams:
            continue
        if spans and i <= spans[-1][1] - min_words + 1:  # continues the previous match
            spans[-1][1] = i + min_words
        else:
            spans.append([i, i + min_words])
    passages = dict.fromkeys(" ".join(s[a:b]) for a, b in spans)
    return sorted(passages, key=lambda p: -len(p.split()))


# --------------------------------------------------------------------------- #
# Risk quarantine
# --------------------------------------------------------------------------- #


def assess_risk(profile: ProfileConfig, fs: FactSheet, script: BriefingScript | None = None) -> RiskAssessment:
    """Case-insensitive substring match, so compounds (e.g. 'Mordprozess') are caught."""
    haystack = unicodedata.normalize("NFKC", "\n".join(
        [fs.title, fs.summary, fs.source_text] + ([script.all_text()] if script else [])
    )).casefold()
    matched = [
        kw for kw in profile.compliance.quarantine_keywords
        if unicodedata.normalize("NFKC", kw).casefold() in haystack
    ]
    if not matched:
        return RiskAssessment(risk_level="low")
    return RiskAssessment(
        risk_level="high", matched_terms=matched, quarantine_action=profile.compliance.quarantine_action
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def run_qa(profile: ProfileConfig, fs: FactSheet, script: BriefingScript) -> QAReport:
    comp = profile.compliance
    issues: list[QAIssue] = []

    # Isolation: never evaluate one profile's script with another's rules/facts.
    if not (script.profile_id == fs.profile_id == profile.profile_id):
        issues.append(QAIssue(code="profile_mismatch", message="script, factsheet and profile disagree",
                              detail={"script": script.profile_id, "factsheet": fs.profile_id, "profile": profile.profile_id}))
    if script.story_hash != fs.story_hash:
        issues.append(QAIssue(code="story_mismatch", message="script was generated for a different story"))

    level = profile.level(script.level_id)

    # Structure
    expected = [s.id for s in profile.episode.sections]
    got = [s.id for s in script.sections]
    if got != expected:
        issues.append(QAIssue(code="sections", message="section ids/order differ from profile", detail={"expected": expected, "got": got}))
    if any(not s.text.strip() for s in script.sections):
        issues.append(QAIssue(code="empty_section", message="a section has no narration"))
    words = script.word_count
    if not level.target_words_min <= words <= level.target_words_max:
        issues.append(QAIssue(code="word_count", message=f"{words} words outside {level.target_words_min}-{level.target_words_max}"))
    if len(script.vocabulary) < level.min_vocab_items:
        issues.append(QAIssue(code="vocabulary", message=f"{len(script.vocabulary)} vocab items < {level.min_vocab_items}"))
    if len(script.redemittel) < level.min_redemittel:
        issues.append(QAIssue(code="redemittel", message=f"{len(script.redemittel)} redemittel < {level.min_redemittel}"))
    if len(script.comprehension_questions) != profile.episode.comprehension_questions:
        issues.append(QAIssue(code="questions", message="wrong number of comprehension questions"))

    # Sources
    known = {canonical_url(s.url) for s in fs.sources}
    attributed = [s for s in script.sources if canonical_url(s.url) in known]
    unknown = [s.url for s in script.sources if canonical_url(s.url) not in known]
    if len(attributed) < comp.min_source_attribution_count:
        issues.append(QAIssue(code="source_attribution", message=f"{len(attributed)} verified sources < {comp.min_source_attribution_count}"))
    if unknown:
        issues.append(QAIssue(code="unknown_source", message="script cites URLs not in the FactSheet", detail={"urls": unknown}))

    # Grounding
    bad_numbers, bad_dates = check_grounding(profile, fs, script)
    if bad_numbers:
        issues.append(QAIssue(code="ungrounded_number", message="numbers not found in FactSheet", detail={"values": bad_numbers}))
    if bad_dates:
        issues.append(QAIssue(code="ungrounded_date", message="dates not found in FactSheet", detail={"values": bad_dates}))

    # Overlap (source text is in memory only; absence fails closed)
    source = "\n".join(p for p in (fs.title, fs.summary, fs.source_text) if p)
    if not fs.source_text and not fs.summary:
        issues.append(QAIssue(code="no_source_text", message="no source text available for overlap check"))
    text = script.all_text()
    ratio = overlap_ratio(text, source, profile.qa.overlap_ngram_size)
    run_len, run_text = longest_verbatim_run(text, source)
    if ratio > comp.max_source_overlap_ratio:
        issues.append(QAIssue(code="source_overlap", message=f"overlap {ratio:.3f} > {comp.max_source_overlap_ratio}",
                              detail={"excerpts": copied_passages(text, source, comp.max_verbatim_words // 2 + 1)[:12]}))
    if run_len > comp.max_verbatim_words:
        issues.append(QAIssue(code="verbatim_run", message=f"{run_len} consecutive source words > {comp.max_verbatim_words}",
                              detail={"excerpt": run_text,
                                      "excerpts": copied_passages(text, source, comp.max_verbatim_words + 1)}))

    risk = assess_risk(profile, fs, script)

    return QAReport(
        profile_id=profile.profile_id,
        level_id=script.level_id,
        story_hash=fs.story_hash,
        passed=not issues,
        issues=issues,
        word_count=words,
        overlap_ratio=round(ratio, 4),
        longest_verbatim_run=run_len,
        ungrounded_numbers=bad_numbers,
        ungrounded_dates=bad_dates,
        risk=risk,
    )


def feedback_from_report(report: QAReport) -> list[str]:
    """Turn QA failures into actionable instructions for a regeneration attempt."""
    notes = [i.message for i in report.issues]
    if report.ungrounded_numbers:
        notes.append(f"Remove or replace these numbers, which are not in FACTS: {report.ungrounded_numbers}")
    if report.ungrounded_dates:
        notes.append(f"Remove these dates, which are not in DATES: {report.ungrounded_dates}")
    copied = dict.fromkeys(e for i in report.issues for e in i.detail.get("excerpts", []))
    notes += [f'Rephrase this copied passage with different words and sentence structure: "{e}"' for e in copied]
    return notes
