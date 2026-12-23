from __future__ import annotations

from datetime import date

import httpx
import pytest

from dailybriefing.config import ProfileConfig
from dailybriefing.db import MemoryDatabase, RunRecord
from dailybriefing.facts import extractor_for, format_date
from dailybriefing.ingest import IngestError, canonical_url, ingest, story_hash

FEED_A = "https://feeds.example.org/a.xml"
FEED_B = "https://feeds.example.org/b.xml"

RSS_A = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Example News</title>
<item><title>Neuer Radweg eröffnet</title><link>https://example.org/radweg?utm_source=rss</link>
  <description>Teaser zum Radweg</description><pubDate>Wed, 12 Mar 2025 08:00:00 +0000</pubDate></item>
<item><title>Haushalt beschlossen</title><link>https://example.org/haushalt</link>
  <description>Teaser zum Haushalt</description><pubDate>Tue, 11 Mar 2025 08:00:00 +0000</pubDate></item>
</channel></rss>"""

# Same radweg story (different tracking param) + a title duplicate under another URL.
RSS_B = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Other Wire</title>
<item><title>Neuer Radweg eröffnet</title><link>https://example.org/radweg?utm_medium=feed</link>
  <pubDate>Wed, 12 Mar 2025 07:00:00 +0000</pubDate></item>
<item><title>Neuer Radweg  eröffnet!</title><link>https://mirror.example.net/radweg-copy</link>
  <pubDate>Wed, 12 Mar 2025 06:00:00 +0000</pubDate></item>
</channel></rss>"""

PARAGRAPHS = [
    "Die Stadt Musterhausen hat am 12. März 2025 einen neuen Radweg eröffnet, der mehrere Stadtteile verbindet.",
    "Nach Angaben der Verwaltung kostete das Projekt insgesamt 3,5 Millionen Euro und wurde zum Teil vom Land gefördert.",
    "Rund 1.200 Menschen nutzen die Strecke bereits täglich; bis zum 01.06.2026 soll die Nutzung um 15 Prozent steigen.",
    "Die Bürgermeisterin erklärte, man wolle den Verkehr in der Innenstadt beruhigen und die Luftqualität verbessern.",
    "Kritiker bemängeln dagegen, dass an mehreren Kreuzungen noch sichere Übergänge für Fußgängerinnen fehlen würden.",
    "Der Fahrradclub begrüßte den Ausbau grundsätzlich, forderte aber eine bessere Beleuchtung entlang der gesamten Route.",
    "Weitere Abschnitte sollen in den kommenden Jahren folgen, sofern der Stadtrat die nötigen Mittel bereitstellt.",
]
ARTICLE_HTML = (
    "<html><head><title>Radweg</title></head><body><nav>Menü Startseite Politik</nav>"
    "<article><h1>Neuer Radweg eröffnet</h1>"
    + "".join(f"<p>{p}</p>" for p in PARAGRAPHS)
    + "</article><footer>Impressum Datenschutz</footer></body></html>"
)


def make_client(routes: dict[str, httpx.Response | Exception]) -> httpx.Client:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        for prefix, result in routes.items():
            if url.startswith(prefix):
                if isinstance(result, Exception):
                    raise result
                return result
        return httpx.Response(404, text="not found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    client.calls = calls  # type: ignore[attr-defined]
    return client


def _routes(**extra):
    routes = {
        FEED_A: httpx.Response(200, content=RSS_A.encode()),
        FEED_B: httpx.Response(200, content=RSS_B.encode()),
        "https://example.org/radweg": httpx.Response(200, text=ARTICLE_HTML),
        "https://example.org/haushalt": httpx.Response(200, text=ARTICLE_HTML.replace("Radweg", "Haushalt")),
    }
    routes.update(extra)
    return routes


@pytest.fixture
def profile(de_profile: ProfileConfig) -> ProfileConfig:
    ingestion = de_profile.ingestion.model_copy(update={"rss_feeds": [FEED_A, FEED_B], "min_article_chars": 300})
    return de_profile.model_copy(update={"ingestion": ingestion})


def test_canonical_url_strips_tracking_and_fragment():
    assert canonical_url("HTTPS://Example.org/a/?utm_source=x&id=3#top") == "https://example.org/a?id=3"
    assert story_hash("https://example.org/a?utm_source=1") == story_hash("https://example.org/a/")


def test_ingest_dedupes_and_extracts_facts(profile):
    sheets = ingest(profile, client=make_client(_routes()))
    assert len(sheets) == 1  # max_stories_per_day = 1, newest first
    fs = sheets[0]
    assert fs.title == "Neuer Radweg eröffnet"
    assert fs.full_article is True
    assert fs.profile_id == "de_b2_c1" and fs.language_code == "de"
    assert "3,5" in fs.numbers and "1.200" in fs.numbers and "15" in fs.numbers
    assert 1200.0 in fs.number_values and 3.5 in fs.number_values
    assert "2025-03-12" in fs.dates and "2026-06-01" in fs.dates
    # Date components must not leak into numbers.
    assert "2025" not in fs.numbers and "01" not in fs.numbers
    assert "Menü" not in fs.source_text  # boilerplate stripped by trafilatura


def test_dedupe_by_url_and_title(profile):
    multi = profile.model_copy(update={"ingestion": profile.ingestion.model_copy(update={"max_stories_per_day": 5})})
    client = make_client(_routes(**{"https://mirror.example.net": httpx.Response(200, text=ARTICLE_HTML)}))
    sheets = ingest(multi, client=client)
    assert [s.title for s in sheets] == ["Neuer Radweg eröffnet", "Haushalt beschlossen"]


def test_source_text_never_serialized(profile):
    fs = ingest(profile, client=make_client(_routes()))[0]
    assert fs.source_text
    dumped = fs.model_dump(mode="json")
    assert "source_text" not in dumped
    assert "Bürgermeisterin" not in fs.model_dump_json()


def test_skips_stories_already_in_db(profile):
    db = MemoryDatabase()
    db.upsert_run(RunRecord(run_date=date(2025, 3, 12), profile_id="de_b2_c1", level="B2",
                            story_hash=story_hash("https://example.org/radweg"), status="qa_passed"))
    sheets = ingest(profile, db=db, client=make_client(_routes()))
    assert [s.title for s in sheets] == ["Haushalt beschlossen"]


def test_errored_story_is_retryable(profile):
    db = MemoryDatabase()
    db.upsert_run(RunRecord(run_date=date(2025, 3, 12), profile_id="de_b2_c1", level="B2",
                            story_hash=story_hash("https://example.org/radweg"), status="error"))
    assert ingest(profile, db=db, client=make_client(_routes()))[0].title == "Neuer Radweg eröffnet"


def test_seen_check_is_profile_scoped(profile):
    db = MemoryDatabase()
    db.upsert_run(RunRecord(run_date=date(2025, 3, 12), profile_id="other_profile", level="B2",
                            story_hash=story_hash("https://example.org/radweg"), status="qa_passed"))
    assert ingest(profile, db=db, client=make_client(_routes()))[0].title == "Neuer Radweg eröffnet"


def test_requires_full_article_skips_to_next(profile):
    routes = _routes(**{"https://example.org/radweg": httpx.Response(500)})
    sheets = ingest(profile, client=make_client(routes))
    assert [s.title for s in sheets] == ["Haushalt beschlossen"]


def test_summary_fallback_when_full_article_optional(profile):
    relaxed = profile.model_copy(update={"ingestion": profile.ingestion.model_copy(update={"require_full_article": False})})
    routes = _routes(**{"https://example.org/radweg": httpx.Response(500)})
    fs = ingest(relaxed, client=make_client(routes))[0]
    assert fs.full_article is False and fs.source_text == "Teaser zum Radweg"


def test_one_failing_feed_is_tolerated(profile):
    routes = _routes(**{FEED_B: httpx.ConnectError("boom")})
    assert len(ingest(profile, client=make_client(routes))) == 1


def test_all_feeds_failing_raises(profile):
    routes = _routes(**{FEED_A: httpx.Response(503), FEED_B: httpx.Response(503)})
    with pytest.raises(IngestError):
        ingest(profile, client=make_client(routes))


def test_french_number_and_date_format(fr_profile):
    ex = extractor_for(fr_profile.language).extract("Le 3 mars 2025, 1 200 personnes ont payé 4,5 euros.")
    assert [d.iso for d in ex.dates] == ["2025-03-03"]
    assert sorted(n.value for n in ex.numbers) == [4.5, 1200.0]


def test_formatted_dates_are_recognized_by_grounding(de_profile, fr_profile):
    assert format_date(de_profile.language, "2026-12-23") == "23. Dezember 2026"
    assert format_date(de_profile.language, "--03-01") == "1. März"
    for profile in (de_profile, fr_profile):
        for month in range(1, 13):
            for iso in (f"2026-{month:02d}-23", f"--{month:02d}-23"):
                found = extractor_for(profile.language).extract(f"x {format_date(profile.language, iso)} x")
                assert [d.iso for d in found.dates] == [iso] and found.numbers == []


def test_configured_source_name_overrides_feed_title(profile):
    named = profile.model_copy(update={"ingestion": profile.ingestion.model_copy(update={"source_names": {FEED_A: "Example"}})})
    assert ingest(named, client=make_client(_routes()))[0].source_name == "Example"


@pytest.mark.parametrize(("text", "expected"), [
    ("am 11. und 25. April wird gewählt", ["--04-11", "--04-25"]),
    ("vom 3. bis 5. Mai 2026", ["2026-05-03", "2026-05-05"]),
    ("vom 3. bis zum 5. Mai", ["--05-03", "--05-05"]),
    ("am 1., 2. und 3. Juni", ["--06-01", "--06-02", "--06-03"]),
])
def test_german_days_sharing_a_month(de_profile, text, expected):
    found = extractor_for(de_profile.language).extract(text)
    assert sorted(d.iso for d in found.dates) == expected and found.numbers == []


def test_french_days_sharing_a_month(fr_profile):
    found = extractor_for(fr_profile.language).extract("les 11 et 25 avril, puis du 1er au 3 mai 2026")
    assert sorted(d.iso for d in found.dates) == ["--04-11", "--04-25", "2026-05-01", "2026-05-03"]
    assert found.numbers == []


def test_numbers_near_dates_stay_numbers(de_profile):
    found = extractor_for(de_profile.language).extract("Es kamen 11 und am 25. April 30 Gäste.")
    assert [d.iso for d in found.dates] == ["--04-25"] and [n.raw for n in found.numbers] == ["11", "30"]
