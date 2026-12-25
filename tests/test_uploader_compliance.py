from __future__ import annotations

import json

import pytest
from conftest import make_factsheet, make_script

from dailybriefing.models import VocabItem
from dailybriefing.qa import RiskAssessment
from dailybriefing.tts import ChapterMark
from dailybriefing.uploader import (
    ComplianceError,
    DryRunUploader,
    UploadError,
    YouTubeUploader,
    build_description,
    build_metadata,
    build_title,
    credentials_from_env,
    decide_privacy,
    resolve_impressum_url,
)

LOW = RiskAssessment(risk_level="low")
HIGH_PRIVATE = RiskAssessment(risk_level="high", matched_terms=["Mord"], quarantine_action="private")
HIGH_SKIP = RiskAssessment(risk_level="high", matched_terms=["Mord"], quarantine_action="skip")
CHAPTERS = [ChapterMark(section_id=s, label=l, start_s=t) for s, l, t in
            [("hook", "Überblick & Hook", 0), ("main_story", "Hauptnachricht", 45.2), ("vocab", "Wortschatz", 270)]]


def _with(profile, **compliance):
    return profile.model_copy(update={"compliance": profile.compliance.model_copy(update=compliance)})


# --- privacy ----------------------------------------------------------------


def test_public_downgraded_without_human_approval(de_profile):
    d = decide_privacy(de_profile, risk=LOW, human_approved=False, requested="public")
    assert d.privacy == "private" and "human review" in d.reasons[0]


def test_public_allowed_with_human_approval(de_profile):
    assert decide_privacy(de_profile, risk=LOW, human_approved=True, requested="public").privacy == "public"


def test_unlisted_also_requires_review(de_profile):
    assert decide_privacy(de_profile, risk=LOW, human_approved=False, requested="unlisted").privacy == "private"


def test_default_privacy_from_profile(de_profile):
    assert decide_privacy(de_profile, risk=LOW, human_approved=True).privacy == de_profile.youtube.default_privacy


def test_quarantine_private_overrides_approval(de_profile):
    d = decide_privacy(de_profile, risk=HIGH_PRIVATE, human_approved=True, requested="public")
    assert d.privacy == "private" and "quarantine" in d.reasons[0]


def test_quarantine_skip_blocks(de_profile):
    with pytest.raises(ComplianceError, match="skip"):
        decide_privacy(de_profile, risk=HIGH_SKIP, human_approved=True)


def test_review_rule_can_be_disabled_per_profile(de_profile):
    relaxed = _with(de_profile, require_human_review_for_public=False)
    assert decide_privacy(relaxed, risk=LOW, human_approved=False, requested="public").privacy == "public"


# --- Impressum --------------------------------------------------------------


def test_impressum_missing_fails_closed(de_profile, monkeypatch):
    de_profile = _with(de_profile, impressum_scope="all")
    monkeypatch.delenv("IMPRESSUM_URL_DE", raising=False)
    with pytest.raises(ComplianceError, match="IMPRESSUM_URL_DE"):
        resolve_impressum_url(de_profile, "private", dry_run=False)


def test_impressum_not_required_in_dry_run(de_profile, monkeypatch):
    monkeypatch.delenv("IMPRESSUM_URL_DE", raising=False)
    assert resolve_impressum_url(de_profile, "public", dry_run=True) is None


def test_impressum_scope_non_private(de_profile, monkeypatch):
    monkeypatch.delenv("IMPRESSUM_URL_DE", raising=False)
    profile = _with(de_profile, impressum_scope="non_private")
    assert resolve_impressum_url(profile, "private", dry_run=False) is None
    with pytest.raises(ComplianceError):
        resolve_impressum_url(profile, "unlisted", dry_run=False)


def test_impressum_must_be_https(de_profile, monkeypatch):
    monkeypatch.setenv("IMPRESSUM_URL_DE", "http://example.org/impressum")
    with pytest.raises(ComplianceError, match="https"):
        resolve_impressum_url(de_profile, "private", dry_run=False)
    monkeypatch.setenv("IMPRESSUM_URL_DE", "https://example.org/impressum")
    assert resolve_impressum_url(de_profile, "private", dry_run=False) == "https://example.org/impressum"


def test_impressum_optional_when_not_required(de_profile, monkeypatch):
    monkeypatch.delenv("IMPRESSUM_URL_DE", raising=False)
    assert resolve_impressum_url(_with(de_profile, require_impressum_url=False), "public", dry_run=False) is None


# --- description & title ------------------------------------------------------


def _script(profile, **kw):
    return make_script(profile, make_factsheet(profile), "B2", **kw)


def test_description_block_order(de_profile):
    script = _script(de_profile)
    desc = build_description(de_profile, de_profile.level("B2"), script, CHAPTERS,
                             cta_url="https://sheets.example/x.html", impressum_url="https://example.org/impressum")
    h = de_profile.framing.headings
    order = [de_profile.framing.cta_label, "zwei zeilen", h.chapters, h.vocabulary, h.sources,
             "Lernmaterial für Sprachlernende", f"{h.impressum} https://example.org/impressum"]
    positions = [desc.index(marker) for marker in order]
    assert positions == sorted(positions)
    assert "00:00 Überblick & Hook\n00:45 Hauptnachricht\n04:30 Wortschatz" in desc
    assert "Niveau: B2" in desc


def test_description_without_cta_or_impressum(de_profile):
    desc = build_description(de_profile, de_profile.level("B2"), _script(de_profile), CHAPTERS,
                             cta_url=None, impressum_url=None)
    assert de_profile.framing.cta_label not in desc and "Impressum:" not in desc


def test_truncation_preserves_protected_blocks(de_profile):
    vocab = [VocabItem(term=f"Wörterbuchbegriff{i} " * 3, gloss="äöü gloss " * 5, example="x") for i in range(200)]
    script = _script(de_profile, vocabulary=vocab)
    desc = build_description(de_profile, de_profile.level("B2"), script, CHAPTERS,
                             cta_url="https://s.example", impressum_url="https://example.org/impressum")
    assert len(desc.encode("utf-8")) <= 5000
    assert desc.rstrip().endswith("Impressum: https://example.org/impressum")
    assert de_profile.framing.headings.sources in desc and script.sources[0].url in desc
    assert " ".join(de_profile.framing.disclosure_footer.split()) in desc
    assert "00:45 Hauptnachricht" in desc
    assert 0 < desc.count("Wörterbuchbegriff") < 600  # some vocab dropped, not all


def test_truncation_shortens_summary_last(de_profile):
    script = _script(de_profile, summary="Sehr langer Text äöü " * 400)
    desc = build_description(de_profile, de_profile.level("B2"), script, CHAPTERS,
                             cta_url=None, impressum_url="https://example.org/impressum")
    assert len(desc.encode("utf-8")) <= 5000 and "Impressum: https://example.org/impressum" in desc


def test_angle_brackets_removed(de_profile):
    script = _script(de_profile, title="A <b>bold</b> title", summary="x < y\nz > w")
    meta = build_metadata(de_profile, script, CHAPTERS, privacy="private", cta_url=None, impressum_url=None)
    assert "<" not in meta.title + meta.description and ">" not in meta.title + meta.description


def test_title_template_and_limit(de_profile):
    level = de_profile.level("C1")
    assert build_title(de_profile, level, _script(de_profile, title="Radweg")) == "Radweg | Deutsch lernen (C1)"
    long = build_title(de_profile, level, _script(de_profile, title="Sehr " * 40))
    assert len(long) == 100 and long.endswith("…")


def test_metadata_and_request_body(de_profile):
    meta = build_metadata(de_profile, _script(de_profile), CHAPTERS, privacy="private", cta_url=None, impressum_url=None)
    body = YouTubeUploader.request_body(meta)
    assert body["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True}
    assert body["snippet"]["defaultLanguage"] == "de" and body["snippet"]["categoryId"] == "27"
    assert "B2" in body["snippet"]["tags"]


def test_credentials_from_profile_env(de_profile, monkeypatch):
    for name in ("YT_REFRESH_TOKEN_DE_B2_C1", "YT_CLIENT_ID", "YT_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(UploadError, match="YT_REFRESH_TOKEN_DE_B2_C1"):
        credentials_from_env(de_profile)
    monkeypatch.setenv("YT_REFRESH_TOKEN_DE_B2_C1", "rt")
    monkeypatch.setenv("YT_CLIENT_ID", "cid")
    monkeypatch.setenv("YT_CLIENT_SECRET", "cs")
    creds = credentials_from_env(de_profile)
    assert creds.refresh_token == "rt" and creds.client_id == "cid"


def test_dry_run_uploader_writes_request(de_profile, tmp_path):
    meta = build_metadata(de_profile, _script(de_profile), CHAPTERS, privacy="private", cta_url=None, impressum_url=None)
    assert DryRunUploader(tmp_path).upload(tmp_path / "ep.mp4", meta) == "dry-run"
    data = json.loads((tmp_path / "ep.upload.json").read_text(encoding="utf-8"))
    assert data["privacy"] == "private" and data["contains_synthetic_media"] is True
