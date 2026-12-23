"""YouTube metadata, compliance gates and upload.

Compliance is fail-closed and entirely driven by ``profile.compliance``:
- privacy: public/unlisted are downgraded to private unless --human-approved
  (when ``require_human_review_for_public``), and quarantined stories honor
  ``quarantine_action``;
- Impressum: a missing URL blocks the upload (scope ``all``) or blocks only
  non-private uploads (scope ``non_private``);
- descriptions never lose sources, the Impressum link or the disclosure footer.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel

from .config import LevelConfig, ProfileConfig
from .models import BriefingScript
from .qa import RiskAssessment
from .tts import ChapterMark

log = logging.getLogger(__name__)

Privacy = Literal["private", "unlisted", "public"]
MAX_DESCRIPTION_BYTES = 5000  # YouTube limit (bytes, UTF-8)
MAX_TITLE_CHARS = 100
MAX_TAGS_CHARS = 500
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
TOKEN_URI = "https://oauth2.googleapis.com/token"


class ComplianceError(RuntimeError):
    pass


class UploadError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Compliance gates
# --------------------------------------------------------------------------- #


@dataclass
class PrivacyDecision:
    privacy: Privacy
    requested: Privacy
    reasons: list[str] = field(default_factory=list)


def decide_privacy(
    profile: ProfileConfig,
    *,
    risk: RiskAssessment,
    human_approved: bool,
    requested: Privacy | None = None,
) -> PrivacyDecision:
    requested = requested or profile.youtube.default_privacy
    decision = PrivacyDecision(privacy=requested, requested=requested)
    if risk.quarantine_action == "skip":
        raise ComplianceError(f"story is quarantined with action 'skip' ({risk.matched_terms})")
    if risk.quarantine_action == "private" and decision.privacy != "private":
        decision.privacy = "private"
        decision.reasons.append(f"quarantine: {risk.matched_terms}")
    if profile.compliance.require_human_review_for_public and not human_approved and decision.privacy != "private":
        decision.privacy = "private"
        decision.reasons.append("human review required (--human-approved not given)")
    return decision


def resolve_impressum_url(profile: ProfileConfig, privacy: Privacy, *, dry_run: bool) -> str | None:
    """Return the Impressum URL, or raise if compliance requires one and it's missing."""
    comp = profile.compliance
    url = os.getenv(comp.impressum_url_env) if comp.impressum_url_env else None
    if url:
        if not url.startswith("https://"):
            raise ComplianceError(f"{comp.impressum_url_env} must be an https:// URL")
        return url
    if not comp.require_impressum_url or dry_run:
        return None
    if comp.impressum_scope == "non_private" and privacy == "private":
        log.warning("no %s set: allowed for private uploads only (impressum_scope=non_private)", comp.impressum_url_env)
        return None
    raise ComplianceError(
        f"{comp.impressum_url_env} is not set but compliance.require_impressum_url is true "
        f"(impressum_scope={comp.impressum_scope}, privacy={privacy})"
    )


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


class VideoMetadata(BaseModel):
    title: str
    description: str
    tags: list[str]
    privacy: Privacy
    category_id: str
    default_language: str
    contains_synthetic_media: bool


def _clean(text: str) -> str:
    # YouTube rejects angle brackets in titles and descriptions.
    return text.replace("<", "‹").replace(">", "›")


def build_title(profile: ProfileConfig, level: LevelConfig, script: BriefingScript) -> str:
    title = profile.youtube.title_template.format(title=script.title.strip(), level=level.id, channel=profile.title)
    title = _clean(" ".join(title.split()))
    return title if len(title) <= MAX_TITLE_CHARS else title[: MAX_TITLE_CHARS - 1].rstrip() + "…"


def _bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def build_description(
    profile: ProfileConfig,
    level: LevelConfig,
    script: BriefingScript,
    chapters: list[ChapterMark],
    *,
    cta_url: str | None,
    impressum_url: str | None,
    max_bytes: int = MAX_DESCRIPTION_BYTES,
) -> str:
    """Six blocks in order; only vocabulary (then the summary) is ever trimmed."""
    fr, h = profile.framing, profile.framing.headings
    cta = f"{fr.cta_label}: {cta_url}" if cta_url else ""
    chapter_block = "\n".join([h.chapters] + [f"{c.timestamp} {c.label}" for c in chapters]) if chapters else ""
    sources = "\n".join([h.sources] + [
        f"• {s.title}{f' ({s.publisher})' if s.publisher else ''}: {s.url}" for s in script.sources
    ])
    footer = " ".join(fr.disclosure_footer.split())
    if impressum_url:
        footer += f"\n{h.impressum} {impressum_url}"
    vocab_lines = [f"• {v.term} – {v.gloss}" for v in script.vocabulary]
    summary_lines = [" ".join(line.split()) for line in script.summary.strip().splitlines() if line.strip()][:2]

    def assemble(summary: str, n_vocab: int) -> str:
        summary_block = f"{summary}\n{h.level.rstrip(':')}: {level.id}"
        vocab = "\n".join([h.vocabulary] + vocab_lines[:n_vocab]) if n_vocab else ""
        blocks = [cta, summary_block, chapter_block, vocab, sources, footer]
        return _clean("\n\n".join(b for b in blocks if b))

    summary = "\n".join(summary_lines)
    for n in range(len(vocab_lines), -1, -1):
        text = assemble(summary, n)
        if _bytes(text) <= max_bytes:
            return text
    # Still too long without vocabulary: shorten the summary, never the protected blocks.
    while summary and _bytes(assemble(summary, 0)) > max_bytes:
        summary = summary[: max(0, len(summary) - 50)].rstrip()
        text = assemble(summary + "…" if summary else "", 0)
        if _bytes(text) <= max_bytes:
            return text
    raise ComplianceError("description cannot fit sources and disclosure footer within YouTube's limit")


def build_tags(profile: ProfileConfig, level: LevelConfig, script: BriefingScript) -> list[str]:
    tags, total = [], 0
    for tag in [*profile.youtube.tags, level.id, *(v.term for v in script.vocabulary)]:
        tag = _clean(" ".join(tag.split()))[:100]
        cost = len(tag) + (2 if " " in tag else 0) + (1 if tags else 0)
        if tag and tag not in tags and total + cost <= MAX_TAGS_CHARS:
            tags.append(tag)
            total += cost
    return tags


def build_metadata(
    profile: ProfileConfig,
    script: BriefingScript,
    chapters: list[ChapterMark],
    *,
    privacy: Privacy,
    cta_url: str | None,
    impressum_url: str | None,
) -> VideoMetadata:
    level = profile.level(script.level_id)
    return VideoMetadata(
        title=build_title(profile, level, script),
        description=build_description(profile, level, script, chapters, cta_url=cta_url, impressum_url=impressum_url),
        tags=build_tags(profile, level, script),
        privacy=privacy,
        category_id=profile.youtube.category_id,
        default_language=profile.youtube.default_language,
        contains_synthetic_media=profile.compliance.require_ai_disclosure,
    )


# --------------------------------------------------------------------------- #
# Uploaders
# --------------------------------------------------------------------------- #


class Uploader(Protocol):
    def upload(self, video: Path, meta: VideoMetadata) -> str: ...


class DryRunUploader:
    """Writes the would-be request to disk instead of calling YouTube."""

    def __init__(self, out_dir: Path):
        self._out = out_dir

    def upload(self, video: Path, meta: VideoMetadata) -> str:
        self._out.mkdir(parents=True, exist_ok=True)
        path = self._out / f"{video.stem}.upload.json"
        path.write_text(json.dumps({"video": str(video), **meta.model_dump()}, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("dry run: wrote upload request %s", path)
        return "dry-run"


def credentials_from_env(profile: ProfileConfig):
    from google.oauth2.credentials import Credentials

    token = os.getenv(profile.youtube.refresh_token_env)
    client_id, client_secret = os.getenv("YT_CLIENT_ID"), os.getenv("YT_CLIENT_SECRET")
    missing = [n for n, v in [(profile.youtube.refresh_token_env, token), ("YT_CLIENT_ID", client_id),
                              ("YT_CLIENT_SECRET", client_secret)] if not v]
    if missing:
        raise UploadError(f"missing YouTube OAuth settings: {', '.join(missing)} (run scripts/yt_auth.py)")
    return Credentials(None, refresh_token=token, token_uri=TOKEN_URI, client_id=client_id,
                       client_secret=client_secret, scopes=YT_SCOPES)


class YouTubeUploader:
    RETRIABLE = {500, 502, 503, 504}

    def __init__(self, credentials, *, sleep=time.sleep):
        from googleapiclient.discovery import build

        self._yt = build("youtube", "v3", credentials=credentials, cache_discovery=False)
        self._sleep = sleep

    @staticmethod
    def request_body(meta: VideoMetadata) -> dict:
        return {
            "snippet": {
                "title": meta.title,
                "description": meta.description,
                "tags": meta.tags,
                "categoryId": meta.category_id,
                "defaultLanguage": meta.default_language,
                "defaultAudioLanguage": meta.default_language,
            },
            "status": {
                "privacyStatus": meta.privacy,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": meta.contains_synthetic_media,
            },
        }

    def upload(self, video: Path, meta: VideoMetadata) -> str:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(str(video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
        request = self._yt.videos().insert(part="snippet,status", body=self.request_body(meta), media_body=media)
        response, failures = None, 0
        while response is None:
            try:
                status, response = request.next_chunk()
                if status:
                    log.info("upload %d%%", int(status.progress() * 100))
            except HttpError as exc:
                if exc.resp.status in self.RETRIABLE and failures < 5:
                    failures += 1
                    self._sleep(2 ** failures)
                    continue
                raise UploadError(f"YouTube upload failed: {exc}") from exc
        video_id = response.get("id")
        if not video_id:
            raise UploadError(f"YouTube returned no video id: {response}")
        actual = response.get("status", {}).get("privacyStatus")
        if actual and actual != meta.privacy:
            log.warning("YouTube set privacy to %s (requested %s) — unverified API projects are locked to private",
                        actual, meta.privacy)
        return video_id
