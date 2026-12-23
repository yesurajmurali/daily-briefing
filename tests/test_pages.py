from __future__ import annotations

from datetime import date

from conftest import make_factsheet, make_script

from dailybriefing.models import VocabItem
from dailybriefing.pages import build_index, render_sheet, sheet_url, write_sheet
from dailybriefing.tts import ChapterMark

DAY = date(2025, 3, 12)


def test_sheet_contents(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "C1", sources=fs.sources,
                         vocabulary=[VocabItem(term="a|b", gloss="g", example="{{ liquid }}")] * 5)
    text = render_sheet(de_profile, script, DAY,
                        chapters=[ChapterMark(section_id="hook", label="Überblick & Hook", start_s=0)])
    assert text.startswith('---\ntitle: "Radweg (C1)"\ndate: 2025-03-12')
    assert "{% raw %}" in text and text.rstrip().endswith("{% endraw %}")
    assert "Lernmaterial für Sprachlernende" in text
    assert "**Niveau:** C1 · 2025-03-12" in text
    assert "## Lernwortschatz" in text and "a\\|b" in text
    assert "## Redemittel" in text
    assert "1. q0?" in text
    assert "- `00:00` Überblick & Hook" in text
    for section in de_profile.episode.sections:
        assert f"### {section.label}" in text
    assert "- [Neuer Radweg in Musterhausen](https://example.org/radweg) — Example News" in text


def test_write_sheet_path(de_profile, tmp_path):
    script = make_script(de_profile, make_factsheet(de_profile), "B2")
    path = write_sheet(de_profile, script, DAY, root=tmp_path)
    assert path == tmp_path / "de_b2_c1" / "2025-03-12_B2.md"


def test_sheet_url(de_profile, monkeypatch):
    monkeypatch.delenv("SHEET_URL_DE_B2_C1", raising=False)
    assert sheet_url(de_profile, DAY, "B2") is None
    monkeypatch.setenv("SHEET_URL_DE_B2_C1", "https://user.github.io/repo/")
    assert sheet_url(de_profile, DAY, "B2") == "https://user.github.io/repo/de_b2_c1/sheets/2025-03-12_B2.html"


def test_index_newest_first(de_profile, tmp_path):
    fs = make_factsheet(de_profile)
    for day in (date(2025, 3, 11), DAY):
        for level in ("B2", "C1"):
            write_sheet(de_profile, make_script(de_profile, fs, level, title=f"T {day} {level}"), day, root=tmp_path)
    index = build_index(de_profile, tmp_path / "de_b2_c1")
    assert index.index("## 2025-03-12") < index.index("## 2025-03-11")
    assert "- **B2** — [T 2025-03-12 B2 (B2)](sheets/2025-03-12_B2.html)" in index
    assert de_profile.framing.headings.index_title in index
