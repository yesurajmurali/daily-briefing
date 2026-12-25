"""RSS/Atom ingestion and full-article fact extraction.

Article bodies are fetched once, used to build a ``FactSheet`` and held in
memory for script generation and overlap QA. Only extracted facts and the
source URL are ever persisted.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx

from .config import ProfileConfig
from .db import Database
from .facts import extractor_for
from .models import FactSheet

log = logging.getLogger(__name__)

USER_AGENT = "DailyBriefing/0.1 (language-learning study material; fact extraction only)"
_TRACKING_PARAMS = re.compile(r"^(utm_\w+|fbclid|gclid|mc_\w+|at_\w+|wt_\w+|xtor)$", re.IGNORECASE)


class IngestError(RuntimeError):
    pass


@dataclass(frozen=True)
class FeedItem:
    title: str
    url: str
    summary: str
    published_at: datetime | None
    source_name: str


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not _TRACKING_PARAMS.match(k)])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def story_hash(url: str) -> str:
    return hashlib.sha256(canonical_url(url).encode("utf-8")).hexdigest()[:16]


def _title_key(title: str) -> str:
    text = unicodedata.normalize("NFKC", title).casefold()
    return re.sub(r"\W+", " ", text).strip()


def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _published(entry) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        value = entry.get(key)
        if value:
            return datetime(*value[:6], tzinfo=timezone.utc)
    return None


def parse_feed(content: bytes, feed_url: str, source_name: str | None = None) -> list[FeedItem]:
    parsed = feedparser.parse(content)
    if parsed.bozo and not parsed.entries:
        raise IngestError(f"could not parse feed {feed_url}: {parsed.get('bozo_exception')}")
    source_name = source_name or _strip_html(parsed.feed.get("title", "")) or urlsplit(feed_url).netloc
    items = []
    for entry in parsed.entries:
        url = entry.get("link")
        title = _strip_html(entry.get("title", ""))
        if not url or not title:
            continue
        items.append(
            FeedItem(
                title=title,
                url=url,
                summary=_strip_html(entry.get("summary", "")),
                published_at=_published(entry),
                source_name=source_name,
            )
        )
    return items


def fetch_feed(client: httpx.Client, feed_url: str, source_name: str | None = None) -> list[FeedItem]:
    response = client.get(feed_url)
    response.raise_for_status()
    return parse_feed(response.content, feed_url, source_name)


def extract_article_text(html: str, url: str) -> str | None:
    import trafilatura

    return trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=False,
        favor_precision=True,
    )


def fetch_article_text(client: httpx.Client, url: str, max_chars: int) -> str | None:
    try:
        response = client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("article fetch failed for %s: %s", url, exc)
        return None
    text = extract_article_text(response.text, url)
    if not text:
        return None
    return text[:max_chars]


def dedupe(items: list[FeedItem]) -> list[FeedItem]:
    """Drop repeats by canonical URL and by normalized title; keep newest first."""
    ordered = sorted(items, key=lambda i: i.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    seen_hashes: set[str] = set()
    seen_titles: set[str] = set()
    unique = []
    for item in ordered:
        h, t = story_hash(item.url), _title_key(item.title)
        if h in seen_hashes or t in seen_titles:
            continue
        seen_hashes.add(h)
        seen_titles.add(t)
        unique.append(item)
    return unique


def build_factsheet(profile: ProfileConfig, item: FeedItem, body: str, *, full_article: bool, now: datetime) -> FactSheet:
    extractor = extractor_for(profile.language)
    text = "\n".join(part for part in (item.title, item.summary, body) if part)
    extraction = extractor.extract(text)

    numbers: list[str] = []
    values: list[float] = []
    for n in extraction.numbers:
        if n.raw not in numbers:
            numbers.append(n.raw)
            values.append(n.value)

    dates: list[str] = []
    for d in extraction.dates:
        if d.iso not in dates:
            dates.append(d.iso)
    if item.published_at:
        published = item.published_at.date().isoformat()
        if published not in dates:
            dates.append(published)

    return FactSheet(
        profile_id=profile.profile_id,
        language_code=profile.language.code,
        story_hash=story_hash(item.url),
        title=item.title,
        summary=item.summary,
        url=item.url,
        source_name=item.source_name,
        published_at=item.published_at,
        fetched_at=now,
        full_article=full_article,
        numbers=numbers,
        number_values=values,
        dates=dates,
        source_text=body,
    )


def fetch_feeds(client: httpx.Client, profile: ProfileConfig) -> list[FeedItem]:
    """Items of all feeds; a failing feed is skipped, but not all of them."""
    cfg = profile.ingestion
    items: list[FeedItem] = []
    failures = 0
    for feed_url in cfg.rss_feeds:
        try:
            items.extend(fetch_feed(client, feed_url, cfg.source_names.get(feed_url)))
        except (httpx.HTTPError, IngestError) as exc:
            failures += 1
            log.warning("feed %s failed: %s", feed_url, exc)
    if failures == len(cfg.rss_feeds):
        raise IngestError(f"all {failures} feeds failed for profile {profile.profile_id}")
    return items


def ingest(
    profile: ProfileConfig,
    *,
    db: Database | None = None,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> list[FactSheet]:
    """Return up to ``max_stories_per_day`` new FactSheets for ``profile``."""
    cfg = profile.ingestion
    now = now or datetime.now(timezone.utc)
    owns_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=cfg.request_timeout_s,
        follow_redirects=True,
    )
    try:
        items = fetch_feeds(client, profile)
        factsheets: list[FactSheet] = []
        for item in dedupe(items):
            if len(factsheets) >= cfg.max_stories_per_day:
                break
            if db is not None and db.story_seen(profile.profile_id, story_hash(item.url)):
                continue

            body, full = "", False
            if cfg.fetch_full_article:
                text = fetch_article_text(client, item.url, cfg.max_article_chars)
                if text and len(text) >= cfg.min_article_chars:
                    body, full = text, True
            if not full:
                if cfg.require_full_article:
                    log.info("skipping %s: no usable full article", item.url)
                    continue
                body = item.summary

            factsheets.append(build_factsheet(profile, item, body, full_article=full, now=now))
        return factsheets
    finally:
        if owns_client:
            client.close()
