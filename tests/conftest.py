from __future__ import annotations

import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dailybriefing.config import ProfileConfig, load_profile
from dailybriefing.models import BriefingScript, FactSheet, ScriptSection, SourceRef, VocabItem

# Fixed copies, so that editing the real profiles does not change what is tested.
PROFILES = Path(__file__).resolve().parent / "profiles"
OVERVIEW_PROFILES = PROFILES / "overview"  # news overview with exercises
SHIPPED_PROFILES = Path(__file__).resolve().parents[1] / "profiles"
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "YT_", "SUPABASE", "CLOUDFLARE")


@pytest.fixture(autouse=True)
def no_real_services(monkeypatch):
    """Tests must never use the developer's accounts: no .env, no credentials, no network."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    for name in list(os.environ):
        if any(marker in name for marker in _SECRET_MARKERS):
            monkeypatch.delenv(name)

    connect = socket.socket.connect

    def local_only(self, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"test tried to connect to {address[0]}")
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.fixture
def de_profile() -> ProfileConfig:
    return load_profile("de_b2_c1", PROFILES)


@pytest.fixture
def fr_profile() -> ProfileConfig:
    return load_profile("fr_b1_b2", PROFILES)


ARTICLE_DE = (
    "Die Stadt Musterhausen hat am 12. März 2025 einen neuen Radweg eröffnet. "
    "Nach Angaben der Verwaltung kostete das Projekt 3,5 Millionen Euro. "
    "Rund 1.200 Menschen nutzen die Strecke bereits täglich, und die Nutzung soll um 15 Prozent steigen. "
    "Die Bürgermeisterin erklärte, man wolle den Verkehr in der Innenstadt deutlich beruhigen und "
    "gleichzeitig die Luftqualität für alle Bewohnerinnen und Bewohner nachhaltig verbessern."
)


def make_factsheet(profile: ProfileConfig, text: str = ARTICLE_DE, **overrides) -> FactSheet:
    from dailybriefing.ingest import FeedItem, build_factsheet

    item = FeedItem(
        title=overrides.pop("title", "Neuer Radweg in Musterhausen"),
        url=overrides.pop("url", "https://example.org/radweg"),
        summary=overrides.pop("summary", ""),
        published_at=datetime(2025, 3, 12, 8, tzinfo=timezone.utc),
        source_name="Example News",
    )
    fs = build_factsheet(profile, item, text, full_article=True, now=datetime(2025, 3, 12, 9, tzinfo=timezone.utc))
    return fs.model_copy(update=overrides) if overrides else fs


def make_script(profile: ProfileConfig, fs: FactSheet, level_id: str, *, main_text: str = "", **overrides) -> BriefingScript:
    """A structurally valid script whose filler is neutral (no overlap, no numbers)."""
    level = profile.level(level_id)
    sections = profile.episode.sections
    target = (level.target_words_min + level.target_words_max) // 2
    extra = len(main_text.split())
    per = (target - extra) // len(sections)
    built = []
    for i, sec in enumerate(sections):
        filler = " ".join(f"wort{(i * 13 + j) % 89}" for j in range(per))
        text = f"{main_text} {filler}".strip() if i == 1 else filler
        built.append(ScriptSection(id=sec.id, label=sec.label, text=text))
    data = dict(
        profile_id=profile.profile_id,
        level_id=level_id,
        language_code=profile.language.code,
        story_hash=fs.story_hash,
        title="Radweg",
        summary="zwei zeilen\nzusammenfassung",
        sections=built,
        vocabulary=[VocabItem(term=f"t{i}", gloss=f"g{i}", example=f"e{i}") for i in range(level.min_vocab_items)],
        redemittel=[f"r{i}" for i in range(level.min_redemittel)],
        comprehension_questions=[f"q{i}?" for i in range(profile.episode.comprehension_questions)],
        sources=[SourceRef(title=fs.title, url=fs.url)],
    )
    data.update(overrides)
    return BriefingScript(**data)
