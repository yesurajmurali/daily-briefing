"""End-to-end runner tests with every provider mocked (needs FFmpeg)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
import yaml
from conftest import ARTICLE_DE, PROFILES, make_factsheet

from dailybriefing import run as run_mod
from dailybriefing import tts
from dailybriefing.config import load_profile_file
from dailybriefing.db import MemoryDatabase
from dailybriefing.media import ffmpeg_available

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg not installed")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Small, fast profile + mocked ingest/LLM/TTS/images, isolated output dir."""
    data = yaml.safe_load((PROFILES / "de_b2_c1.yaml").read_text(encoding="utf-8"))
    for level in data["levels"]:
        level.update(target_words_min=100, target_words_max=140)
    data["episode"]["shared_panels"] = 2
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "de_b2_c1.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    profile = load_profile_file(profiles / "de_b2_c1.yaml")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DAILYBRIEFING_PROFILES_DIR", str(profiles))
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    monkeypatch.setenv("IMAGE_PROVIDER", "mock")
    for name in ("TTS_PROVIDER_DE_B2", "TTS_PROVIDER_DE_C1", "IMPRESSUM_URL_DE", "SHEET_URL_DE_B2_C1"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tts, "MIN_CHAPTER_S", 1.0)  # mock sections are ~5 s
    monkeypatch.setattr(tts, "MOCK_WORDS_PER_SECOND", 5.0)

    db = MemoryDatabase()
    monkeypatch.setattr(run_mod, "get_database", lambda dry_run: db)
    story = {"text": ARTICLE_DE}

    def fake_ingest(p, db=None, client=None, now=None):
        fs = make_factsheet(p, text=story["text"])
        return [] if db is not None and db.story_seen(p.profile_id, fs.story_hash) else [fs]

    monkeypatch.setattr(run_mod, "ingest", fake_ingest)
    return {"db": db, "profile": profile, "tmp": tmp_path, "story": story}


def _statuses(db):
    return {r.level: r.status for r in db.runs.values()}


def test_dry_run_end_to_end(env):
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock"]) == 0
    db, tmp = env["db"], env["tmp"]
    assert _statuses(db) == {"B2": "uploaded", "C1": "uploaded"}

    videos = sorted((tmp / "output" / "videos").rglob("*.mp4"))
    assert [v.name.split("_")[-1] for v in videos] == ["B2.mp4", "C1.mp4"]
    panels = list((tmp / "output" / "panels").rglob("panel_*.png"))
    assert len(panels) == 3  # one per picture section, shared by both levels

    sheets = sorted((tmp / "output" / "pages" / "de_b2_c1").glob("*.md"))
    assert [s.name.split("_")[-1] for s in sheets] == ["B2.md", "C1.md"]

    uploads = sorted((tmp / "output" / "dry-run").rglob("*.upload.json"))
    meta = json.loads(uploads[0].read_text(encoding="utf-8"))
    assert meta["privacy"] == "private" and meta["contains_synthetic_media"] is True
    assert "00:00 " in meta["description"]

    events = {(a.event, a.status) for a in db.audit}
    assert ("qa_report", "pass") in events and ("privacy_decision", "private") in events
    assert ("upload", "pass") in events


def test_rerun_same_day_is_idempotent(env):
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock"]) == 0
    uploads_before = [a for a in env["db"].audit if a.event == "upload"]
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock"]) == 0
    assert [a for a in env["db"].audit if a.event == "upload"] == uploads_before


def test_until_qa_then_resume(env):
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock", "--until", "qa"]) == 0
    assert _statuses(env["db"]) == {"B2": "qa_passed", "C1": "qa_passed"}
    assert not (env["tmp"] / "output" / "videos").exists()
    qa_reports = sum(a.event == "qa_report" for a in env["db"].audit)
    # Resume continues from stored scripts: no new LLM/QA work.
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock"]) == 0
    assert _statuses(env["db"]) == {"B2": "uploaded", "C1": "uploaded"}
    assert sum(a.event == "qa_report" for a in env["db"].audit) == qa_reports


def test_single_level(env):
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock", "--levels", "C1", "--until", "tts"]) == 0
    assert _statuses(env["db"]) == {"C1": "qa_passed"}


def test_quarantine_private_forces_private(env):
    env["story"]["text"] = ARTICLE_DE + " Die Polizei meldete eine Festnahme."
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock",
                         "--human-approved", "--privacy", "public"]) == 0
    decisions = [a for a in env["db"].audit if a.event == "privacy_decision"]
    assert {d.status for d in decisions} == {"private"}
    assert any("quarantine" in r for d in decisions for r in d.details["reasons"])


def test_human_approved_public(env):
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock",
                         "--human-approved", "--privacy", "public"]) == 0
    assert {a.status for a in env["db"].audit if a.event == "privacy_decision"} == {"public"}


def test_real_run_preflight_fails_without_credentials(env, monkeypatch):
    for name in ("YT_REFRESH_TOKEN_DE_B2_C1", "YT_CLIENT_ID", "YT_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    assert run_mod.main(["--profile", "de_b2_c1", "--llm", "mock"]) == 1
    assert env["db"].runs == {}  # nothing was generated


def test_real_run_preflight_fails_without_impressum(env, monkeypatch):
    path = env["tmp"] / "profiles" / "de_b2_c1.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["compliance"]["impressum_scope"] = "all"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("YT_REFRESH_TOKEN_DE_B2_C1", "rt")
    monkeypatch.setenv("YT_CLIENT_ID", "cid")
    monkeypatch.setenv("YT_CLIENT_SECRET", "cs")
    assert run_mod.main(["--profile", "de_b2_c1", "--llm", "mock"]) == 1
    assert env["db"].runs == {}


def test_qa_failure_exit_code(env, monkeypatch):
    from dailybriefing import scripts

    original = scripts.MockProvider.generate_json

    def hallucinate(self, system, user):
        data = json.loads(original(self, system, user))
        data["sections"][1]["text"] += " Es kostete 999 Euro."
        return json.dumps(data)

    monkeypatch.setattr(scripts.MockProvider, "generate_json", hallucinate)
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock"]) == 2
    assert _statuses(env["db"]) == {"B2": "qa_failed", "C1": "qa_failed"}
    assert not (env["tmp"] / "output" / "videos").exists()


def test_overview_end_to_end(env, monkeypatch):
    """The shipped overview profile, with every provider mocked."""
    from conftest import SHIPPED_PROFILES

    from dailybriefing import digest
    from dailybriefing.ingest import FeedItem

    data = yaml.safe_load((SHIPPED_PROFILES / "de_b2_c1.yaml").read_text(encoding="utf-8"))
    for level in data["levels"]:
        level["target_words_min"] = 100
    data["episode"].update(shared_panels=3)
    assert data["render"]["translation"]
    data["episode"]["digest"].update(stories=3, min_stories=3, story_words=40)
    path = env["tmp"] / "profiles" / "de_b2_c1.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    now = datetime.now(timezone.utc)
    items = [FeedItem(title=f"Titel {c}", url=f"https://example.org/{c}", summary="", published_at=now, source_name=c)
             for c in "abcd"]
    monkeypatch.setattr(digest, "fetch_feeds", lambda client, profile: items)
    monkeypatch.setattr(digest, "fetch_article_text", lambda client, url, max_chars: f"Artikel {url[-1]}. " * 80)

    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock", "--levels", "B2"]) == 0
    assert _statuses(env["db"]) == {"B2": "uploaded"}
    meta = json.loads(next((env["tmp"] / "output" / "dry-run").rglob("*.upload.json")).read_text(encoding="utf-8"))
    assert all(f"headline {c}" in meta["description"] for c in "abc")  # one chapter per story
    assert all(f"https://example.org/{c}" in meta["description"] for c in "abc")
    subtitles = next((env["tmp"] / "output" / "work").rglob("render_B2/translation.srt"), None) or next(
        (env["tmp"] / "output").rglob("translation.srt"))
    assert "EN " in subtitles.read_text(encoding="utf-8")
    # Same day: nothing new. Next day: the stories already shown are not offered again.
    assert run_mod.main(["--profile", "de_b2_c1", "--dry-run", "--llm", "mock", "--levels", "B2"]) == 0
    assert len(env["db"].runs) == 1
    profile = load_profile_file(path)
    args = run_mod._parse_args(["--profile", "de_b2_c1", "--llm", "mock"])
    tomorrow = run_mod.Pipeline(profile, env["db"], run_mod._local_date(profile) + timedelta(days=1), args)
    with pytest.raises(run_mod.IngestError, match="only 1 suitable"):
        tomorrow.overview()
