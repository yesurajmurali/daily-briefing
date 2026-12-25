"""Daily news overview: several short stories in one episode.

One LLM call groups today's feed items into events and ranks them by the
profile's ``episode.digest`` rules; a second, separate call screens each choice
against the "avoid" list. The rules that must always hold (age, mix of
topics, no repeats, article available) are enforced here, not left to the model.
The result is a single ``FactSheet`` covering all stories, and ``expand_profile``
turns the per-story section into one section per story, so every later stage
(script, QA, voice, pictures, chapters) works as for a single story.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, ValidationError

from .config import DigestConfig, ProfileConfig, SectionConfig
from .factcheck import check_statements
from .facts import extractor_for, format_date
from .ingest import (
    USER_AGENT,
    FeedItem,
    IngestError,
    build_factsheet,
    canonical_url,
    dedupe,
    fetch_article_text,
    fetch_feeds,
)
from .models import FactSheet, Story
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, fix_spelling, strict_object, strip_fence

log = logging.getLogger(__name__)

MAX_ITEMS = 200
ARTICLES_PER_STORY = 2
SELECT_ROUNDS = 3  # the model often names fewer events than asked for
SPARE_STORIES = 2  # collected in case a headline fails the fact check

_STR = {"type": "string"}
SELECT_SCHEMA = strict_object(stories={
    "type": "array",
    "items": strict_object(items={"type": "array", "items": {"type": "integer"}}, category=_STR, headline=_STR, reason=_STR),
})


class Pick(BaseModel):
    items: list[int]
    category: str
    headline: str
    reason: str = ""


class _Picks(BaseModel):
    stories: list[Pick]


SCREEN_SCHEMA = strict_object(verdicts={
    "type": "array",
    "items": strict_object(n={"type": "integer"}, explanation=_STR, violates={"type": "array", "items": {"type": "integer"}},
                           serious={"type": "boolean"}, repeats={"type": "boolean"}),
})


class _Verdict(BaseModel):
    n: int
    explanation: str = ""
    violates: list[int]
    serious: bool
    repeats: bool = False


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


HEADLINE_SCHEMA = strict_object(
    headlines={"type": "array", "items": strict_object(n={"type": "integer"}, text=_STR)},
)


class _Headline(BaseModel):
    n: int
    text: str


class _Headlines(BaseModel):
    headlines: list[_Headline]


def expand_profile(profile: ProfileConfig, fs: FactSheet) -> ProfileConfig:
    """Replace the per-story section by one section per story, labelled with its headline."""
    if not fs.stories:
        return profile
    sections: list[SectionConfig] = []
    for s in profile.episode.sections:
        if not s.per_story:
            sections.append(s)
            continue
        sections += [
            SectionConfig(id=f"{s.id}_{i}", label=story.headline, weight=s.weight / len(fs.stories), visual=s.visual)
            for i, story in enumerate(fs.stories, start=1)
        ]
    episode = profile.episode.model_copy(update={"sections": sections})
    return profile.model_copy(update={"episode": episode})


def recent_items(items: list[FeedItem], now: datetime, max_age_hours: int) -> list[FeedItem]:
    oldest = now - timedelta(hours=max_age_hours)
    return [i for i in dedupe(items) if i.published_at and oldest <= i.published_at <= now + timedelta(hours=1)]


def build_prompts(profile: ProfileConfig, items: list[FeedItem], covered: list[str]) -> tuple[str, str]:
    cfg, lang = profile.episode.digest, profile.language
    avoid = "\n".join(f"- {t}" for t in cfg.avoid)
    prefer = "\n".join(f"- {t}" for t in cfg.prefer)
    system = f"""You are the editor of a neutral daily news overview for people who learn {lang.name}.
From the numbered feed items, choose the {cfg.stories * 3} most suitable events of the day, best first.

What counts as suitable:
- Something that HAS HAPPENED or has been officially decided, measured or published: who or what, where, when.
- It can be told completely in four neutral sentences without anybody's opinion, and viewers from any country or
  political camp would accept the description as correct.
- It matters to many people, or it is informative. Take the important events first, including wars and politics,
  if they meet the two points above (for example: a ceasefire began, a law was passed, an election result).

Never choose:
{avoid}

Good topics besides the main events of the day:
{prefer}

For each event return:
- "items": the numbers of ALL feed items that report this same event (several publishers are better than one).
- "category": one lowercase English word, e.g. politics, conflict, economy, science, technology, environment, health,
  culture, sport, weather, society. Everything about a war is "conflict".
  Name the event itself, not a reaction to it (not "ambassador summoned" but what happened before).
- "headline": a plain {lang.name} headline of at most 8 words saying what happened. No question, no quote, no judgement,
  no exaggeration, no word the item does not support.
- "reason": why it fits, a few words in English.
Mix the categories, and never list the same event or the same conflict twice.

Return ONLY a JSON object: {{"stories": [{{"items": [3, 17], "category": "...", "headline": "...", "reason": "..."}}]}}"""
    lines = "\n".join(f"[{n}] {i.source_name} | {i.title} | {i.summary[:220]}" for n, i in enumerate(items, start=1))
    seen = "\n".join(f"- {h}" for h in covered) or "- nothing"
    user = f"""ALREADY COVERED OR LOOKED AT (never choose the same event again, unless something new and important happened)
{seen}

FEED ITEMS
{lines}
"""
    return system, user


def select(profile: ProfileConfig, items: list[FeedItem], covered: list[str], provider: LLMProvider, *,
           max_attempts: int = 2) -> list[Pick]:
    system, user = build_prompts(profile, items, covered)
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(system, user, schema=SELECT_SCHEMA, temperature=0.2)
            picks = _Picks.model_validate_json(strip_fence(raw)).stories
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            log.warning("invalid story selection: %s", type(exc).__name__)
            error = exc
            continue
        used: set[int] = set()
        valid = []
        for p in picks:
            numbers = [n for n in dict.fromkeys(p.items) if 1 <= n <= len(items) and n not in used]
            if numbers:
                used.update(numbers)
                valid.append(p.model_copy(update={"items": numbers, "category": p.category.strip().lower()}))
        if valid:
            return valid
    raise ScriptGenerationError("no usable story selection") from error


def screen(profile: ProfileConfig, picks: list[Pick], items: list[FeedItem], provider: LLMProvider, *,
           chosen: list[str] | None = None, max_attempts: int = 2) -> list[tuple[Pick, bool]]:
    """Drop picks that break an "avoid" rule; returns (pick, serious). A pick without a verdict is dropped."""
    rules = "\n".join(f"{n}. {rule}" for n, rule in enumerate(profile.episode.digest.avoid, start=1))
    system = f"""You are a strict, independent reviewer for a neutral news overview. Check every numbered story against each rule.
Judge the EVENT behind the items, not the wording of the headline: the overview will report only the event and leave out
all reactions. If the items contain a confirmed event (something was shot down, opened, signed, passed, measured), reactions
to it in the same items do not break a rule. A decision that a government, parliament or authority HAS TAKEN is an event,
not a plan. A story breaks a rule if nothing else is left, or if the event itself falls under the rule.
Compare the publishers' items with each other. The facts are disputed if they differ on WHETHER the event happened, or
if a side denies or only claims the event itself. If the event is certain and only a detail is open (such as an origin
or a cause), it is not disputed: that detail can be left out or marked as open.

RULES (a story must not contain):
{rules}

Return ONLY a JSON object with one entry per story:
{{"verdicts": [{{"n": 1, "explanation": "<short, in English>", "violates": [<numbers of broken rules, empty if none>],
"serious": <true if the story is about war or weapons, or if people died; false for weather, traffic or a successful rescue>,
"repeats": <true if it is about the same event as a story under ALREADY CHOSEN or as an earlier numbered story, also if it
only adds details, reactions or consequences>}}]}}"""
    user = "ALREADY CHOSEN\n" + ("\n".join(f"- {h}" for h in chosen or []) or "- nothing") + "\n\nSTORIES\n" + "\n\n".join(
        f"[{n}] {p.headline}\n" + "\n".join(f"  - {items[i - 1].source_name}: {items[i - 1].title} | {items[i - 1].summary[:300]}"
                                            for i in p.items[:5])
        for n, p in enumerate(picks, start=1))
    error: Exception | None = None
    for _ in range(max_attempts):
        try:
            raw = provider.generate_json(system, user, schema=SCREEN_SCHEMA, temperature=0.0)
            verdicts = {v.n: v for v in _Verdicts.model_validate_json(strip_fence(raw)).verdicts}
        except LLMUnavailableError:
            raise
        except (ScriptGenerationError, ValidationError) as exc:
            error = exc
            continue
        kept = []
        for n, pick in enumerate(picks, start=1):
            v = verdicts.get(n)
            if v and v.repeats:
                log.info("repeats another story: %r", pick.headline)
            elif v and not v.violates:
                kept.append((pick, v.serious))
            else:
                log.info("not suitable: %r (%s)", pick.headline, f"rules {v.violates}: {v.explanation}" if v else "no verdict")
        return kept
    raise ScriptGenerationError("no usable story screening") from error


def choose(profile: ProfileConfig, items: list[FeedItem], covered: list[str],
           provider: LLMProvider) -> list[tuple[Pick, list[FeedItem], bool]]:
    """Suitable events as (pick, its feed items, serious); looks through the remaining items again while there are too few."""
    wanted = profile.episode.digest.stories + 2 * SPARE_STORIES  # some have no usable article or exceed a limit
    chosen: list[tuple[Pick, list[FeedItem], bool]] = []
    seen, rest = list(covered), items
    for _ in range(SELECT_ROUNDS):
        try:
            picks = select(profile, rest, seen, provider)
            good = screen(profile, picks, rest, provider, chosen=[p.headline for p, _, _ in chosen])
        except LLMUnavailableError:
            raise
        except ScriptGenerationError:
            if not chosen:
                raise
            break
        chosen += [(p, [rest[n - 1] for n in p.items], serious) for p, serious in good]
        seen += [p.headline for p in picks]
        used = {n for p in picks for n in p.items}
        rest = [i for n, i in enumerate(rest, start=1) if n not in used]
        log.info("%d suitable stories, %d feed items left", len(chosen), len(rest))
        if len(chosen) >= wanted or not rest:
            break
    return chosen


def _articles(client: httpx.Client, items: list[FeedItem], cfg: DigestConfig) -> list[tuple[FeedItem, str]]:
    """Up to two articles on the event, from different publishers."""
    found: list[tuple[FeedItem, str]] = []
    for item in items:
        if len(found) == ARTICLES_PER_STORY:
            break
        if any(item.source_name == other.source_name for other, _ in found):
            continue
        text = fetch_article_text(client, item.url, cfg.max_article_chars)
        if text and len(text) >= cfg.min_article_chars:
            found.append((item, text))
    return found


def write_headlines(profile: ProfileConfig, sheets: list[FactSheet], provider: LLMProvider) -> list[str]:
    """Final headlines, written from the articles. "" where the model gives none or adds a number."""
    system = f"""Write one {profile.language.name} headline for each numbered news story, using only its text.
- At most 8 words, plain and complete, saying what happened. No question, quote, judgement, drama or reaction.
- Name the main event itself, not a reaction to it (no summoned ambassadors, statements or demands).
- Keep the certainty of the text: put doubt only on the detail that is open, not on what is certain, or leave the open
  detail out. Do not present something as finished that is still going on.
- Use your own words, not the headlines of the publishers.
{profile.language.spelling_note or ""}
Return ONLY a JSON object: {{"headlines": [{{"n": 1, "text": "..."}}]}}"""
    user = "\n\n".join(f"[{n}]\n{s.source_text}" for n, s in enumerate(sheets, start=1))
    try:
        raw = provider.generate_json(system, user, schema=HEADLINE_SCHEMA, temperature=0.2)
        written = {h.n: " ".join(h.text.split()).rstrip(".") for h in _Headlines.model_validate_json(strip_fence(raw)).headlines}
    except ValidationError as exc:
        raise ScriptGenerationError("invalid headlines") from exc
    extractor = extractor_for(profile.language)
    return [
        h if all(x.value in s.number_values for x in extractor.extract(h).numbers) else ""
        for s, h in ((s, fix_spelling(profile, written.get(n, ""))) for n, s in enumerate(sheets, start=1))
    ]


def build_digest(
    profile: ProfileConfig,
    provider: LLMProvider,
    *,
    covered: list[Story] | None = None,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> FactSheet:
    """Collect today's stories; raises IngestError when there are not enough suitable ones."""
    cfg = profile.episode.digest
    now = now or datetime.now(timezone.utc)
    covered = covered or []
    owns_client = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=profile.ingestion.request_timeout_s,
                                    follow_redirects=True)
    try:
        known = {canonical_url(s.url) for story in covered for s in story.sources}
        items = [i for i in recent_items(fetch_feeds(client, profile), now, cfg.max_age_hours)
                 if canonical_url(i.url) not in known][:MAX_ITEMS]
        if not items:
            raise IngestError("no recent feed items")
        picks = choose(profile, items, [s.headline for s in covered], provider)
        stories: list[Story] = []
        sheets: list[FactSheet] = []
        per_category: Counter[str] = Counter()
        n_serious = 0
        for pick, reports, serious in picks:
            if len(stories) == cfg.stories + SPARE_STORIES:
                break
            if per_category[pick.category] >= cfg.max_per_category:
                log.info("skipping %r: enough %s today", pick.headline, pick.category)
                continue
            if serious and n_serious >= cfg.max_serious:
                log.info("skipping %r: enough serious stories today", pick.headline)
                continue
            articles = _articles(client, reports, cfg)
            if not articles:
                log.info("skipping %r: no usable article", pick.headline)
                continue
            parts = [build_factsheet(profile, item, text, full_article=True, now=now) for item, text in articles]
            merged = _merge(parts)
            story = Story(headline=pick.headline, category=pick.category,
                          sources=[s for p in parts for s in p.sources])
            per_category[pick.category] += 1
            n_serious += serious
            stories.append(story)
            sheets.append(merged)
    finally:
        if owns_client:
            client.close()
    stories, sheets = _finish(profile, stories, sheets, provider)
    if len(stories) < cfg.min_stories:
        raise IngestError(f"only {len(stories)} suitable stories today (at least {cfg.min_stories} needed)")

    today = now.astimezone(ZoneInfo(profile.language.timezone)).date().isoformat()
    urls = "\n".join(canonical_url(s.url) for story in stories for s in story.sources)
    digest = _merge(sheets)
    return digest.model_copy(update={
        "story_hash": hashlib.sha256(f"{today}\n{urls}".encode()).hexdigest()[:16],
        "title": cfg.title.format(date=format_date(profile.language, today)),
        "summary": "",
        "source_name": ", ".join(dict.fromkeys(s.publisher for story in stories for s in story.sources if s.publisher)),
        "published_at": now,
        "dates": list(dict.fromkeys([*digest.dates, today])),
        "source_text": "\n\n".join(f"=== STORY {i}: {story.headline} ===\n{sheet.source_text}"
                                   for i, (story, sheet) in enumerate(zip(stories, sheets), start=1)),
        "stories": stories,
    })


def _finish(profile: ProfileConfig, stories: list[Story], sheets: list[FactSheet],
            provider: LLMProvider) -> tuple[list[Story], list[FactSheet]]:
    """Give every story its checked headline and keep as many stories as the episode needs."""
    if not stories:
        return [], []
    headlines = write_headlines(profile, sheets, provider)
    wrong = {c.quote: c.explanation
             for c in check_statements(profile, _merge(sheets), [h or "-" for h in headlines], provider)}
    kept: list[tuple[Story, FactSheet]] = []
    for story, sheet, headline in zip(stories, sheets, headlines):
        if not headline or headline in wrong:
            log.info("dropping %r: headline not supported (%s)", headline or story.headline, wrong.get(headline, "number or empty"))
        elif len(kept) < profile.episode.digest.stories:
            story = story.model_copy(update={"headline": headline})
            kept.append((story, sheet))
            log.info("story %d [%s] %s (%s)", len(kept), story.category, headline,
                     ", ".join(s.publisher or "" for s in story.sources))
    return [s for s, _ in kept], [s for _, s in kept]


def _merge(sheets: list[FactSheet]) -> FactSheet:
    """One FactSheet with the facts of all given ones; every text is marked with its publisher."""
    numbers = {n: v for s in sheets for n, v in zip(s.numbers, s.number_values)}
    return sheets[0].model_copy(update={
        "numbers": list(numbers),
        "number_values": list(numbers.values()),
        "dates": list(dict.fromkeys(d for s in sheets for d in s.dates)),
        "source_text": "\n\n".join(f"[{s.source_name}] {s.title}\n{s.summary}\n{s.source_text}" for s in sheets),
    })
