from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from conftest import OVERVIEW_PROFILES, SHIPPED_PROFILES, make_script

from dailybriefing import digest as D
from dailybriefing.config import ConfigError, ProfileConfig, load_profile
from dailybriefing.ingest import FeedItem, IngestError
from dailybriefing.models import FactSheet, SourceRef, Story
from dailybriefing.neutrality import apply_findings, check_neutrality
from dailybriefing.factcheck import check_facts
from dailybriefing.overview import OverviewWriter
from dailybriefing.qa import QAIssue, run_qa
from dailybriefing.scripts import MockProvider

NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


@pytest.fixture
def profile() -> ProfileConfig:
    return load_profile("de_b2_c1", OVERVIEW_PROFILES)


class Editor:
    """Fake LLM that answers each kind of request from fixed data."""

    name = "fake"

    def __init__(self, picks, violates=None, serious=(), headlines=None, wrong=(), later=(), repeats=()):
        self.repeats = repeats  # headlines
        self.rounds = [picks, *later]  # nothing more to find after these
        self.picks, self.violates, self.serious = picks, violates or {}, serious
        self.headlines, self.wrong, self.prompts = headlines or {}, wrong, []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.prompts.append((system, user))
        kind = next(iter(schema["properties"]))
        n = sum(line.startswith("[") and line[1].isdigit() for line in user.splitlines())
        if kind == "stories":
            self.picks = self.rounds.pop(0) if self.rounds else []
            return json.dumps({"stories": [{"items": i, "category": c, "headline": h, "reason": ""} for i, c, h in self.picks]})
        if kind == "verdicts":
            return json.dumps({"verdicts": [{"n": k, "explanation": "", "violates": self.violates.get(k, []),
                                             "serious": k in self.serious,
                                             "repeats": self.picks[k - 1][2] in self.repeats} for k in range(1, n + 1)]})
        if kind == "headlines":
            return json.dumps({"headlines": [{"n": k, "text": self.headlines.get(k, f"Meldung {chr(64 + k)}")}
                                             for k in range(1, n + 1)]})
        return json.dumps({"checks": [{"n": k, "evidence": "", "explanation": "x",
                                       "verdict": "contradicted" if k in self.wrong else "supported"} for k in range(1, n + 1)]})


def _items(n):
    return [FeedItem(title=f"Titel {chr(64 + i)}", url=f"https://example.org/{i}", summary="Teaser",
                     published_at=NOW - timedelta(hours=1, minutes=i), source_name=f"Quelle {i % 3}") for i in range(1, n + 1)]


@pytest.fixture
def world(monkeypatch):
    state = {"items": _items(9), "missing": set()}
    monkeypatch.setattr(D, "fetch_feeds", lambda client, profile: state["items"])
    monkeypatch.setattr(D, "fetch_article_text", lambda client, url, max_chars:
                        None if url in state["missing"] else f"Text zu {url[-1]} mit {url[-1]}00 Personen. " * 30)
    return state


def _picks(*categories):
    return [([i], c, f"Wahl {i}") for i, c in enumerate(categories, start=1)]


def _build(profile, editor, **kwargs):
    return D.build_digest(profile, editor, client=object(), now=NOW, **kwargs)


def _urls(fs):
    return [s.url[-1] for s in fs.sources]


def test_digest_combines_stories(profile, world):
    fs = _build(profile, Editor(_picks("a", "b", "c", "d", "e", "f", "g")))
    assert len(fs.stories) == 5 and _urls(fs) == ["1", "2", "3", "4", "5"]
    assert fs.title == "Nachrichten vom 25. Dezember 2026" and "2026-12-25" in fs.dates
    assert {100.0, 500.0} <= set(fs.number_values) and 600.0 not in fs.number_values  # unused spare stories leave no facts
    assert "=== STORY 5" in fs.source_text and "source_text" not in fs.model_dump()
    assert FactSheet.model_validate(fs.model_dump(mode="json")).stories == fs.stories  # survives the database


def test_screening_and_limits_are_enforced(profile, world):
    editor = Editor(_picks("conflict", "politics", "politics", "politics", "a", "b", "c", "d"), violates={1: [4]},
                    serious=(5, 6, 7))
    assert _urls(_build(profile, editor)) == ["2", "3", "5", "6", "8"]  # 1: rule, 4: third politics, 7: third serious


def test_wrong_headline_or_missing_article_drops_the_story(profile, world):
    world["missing"].add("https://example.org/2")
    editor = Editor(_picks("a", "b", "c", "d", "e", "f", "g"), wrong=(1,), headlines={2: "Meldung mit 999 Personen"})
    assert _urls(_build(profile, editor)) == ["4", "5", "6", "7"]  # 1 wrong, 2 no article, 3 invented number


def test_same_event_uses_two_publishers(profile, world):
    fs = _build(profile, Editor([([1, 4, 2, 3], "a", "x"), ([5], "b", "y"), ([5, 6], "c", "z")]))
    # 4 has the same publisher as 1; item 5 is not used twice
    assert [[s.url[-1] for s in story.sources] for story in fs.stories] == [["1", "2"], ["5"], ["6"]]


def test_old_and_covered_items_are_not_offered(profile, world):
    world["items"].append(FeedItem(title="Alt", url="https://example.org/old", summary="",
                                   published_at=NOW - timedelta(days=3), source_name="Q"))
    covered = [Story(headline="Gestern schon", category="a", sources=[SourceRef(title="t", url="https://example.org/1")])]
    editor = Editor(_picks("a", "b", "c", "d"))
    fs = _build(profile, editor, covered=covered)
    offered = editor.prompts[0][1]
    assert "Alt" not in offered and "Titel A" not in offered and "Gestern schon" in offered
    assert "1" not in _urls(fs)


def test_looks_again_when_there_are_too_few_stories(profile, world):
    editor = Editor(_picks("a", "b", "c"), violates={2: [1]}, later=[_picks("d", "e", "f")])
    # second round: numbered among the six items that are left (4 to 9); the screening rejects its second pick, too
    assert _urls(_build(profile, editor)) == ["1", "3", "4", "6"]
    second = [u for _, u in editor.prompts if "FEED ITEMS" in u][1]
    assert "Titel A" not in second and "Wahl 2" in second  # neither offered nor chosen again


def test_the_same_event_is_not_told_twice(profile, world):
    later = [([1], "d", "Neue Details zu Wahl 1"), ([2], "e", "Wahl 5")]
    editor = Editor(_picks("a", "b", "c"), later=[later], repeats=("Neue Details zu Wahl 1",))
    assert _urls(_build(profile, editor)) == ["1", "2", "3", "5"]
    screening = [u for _, u in editor.prompts if u.startswith("ALREADY CHOSEN")][1]
    assert "- Wahl 1\n" in screening


def test_too_few_stories_fail(profile, world):
    with pytest.raises(IngestError, match="only 2 suitable"):
        _build(profile, Editor(_picks("a", "b")))


def test_expanded_profile_gives_a_chapter_per_story(profile, world):
    fs = _build(profile, Editor(_picks("a", "b", "c", "d", "e")))
    expanded = D.expand_profile(profile, fs)
    assert [s.id for s in expanded.episode.sections] == [
        "hook", "news_1", "news_2", "news_3", "news_4", "news_5", "vocab_and_grammar", "comprehension_check"]
    assert expanded.episode.sections[1].label == "Meldung A"
    for level in expanded.levels:
        writer = OverviewWriter(profile, level.id, fs, MockProvider(expanded, level, fs))
        report = run_qa(expanded, fs, writer.write())
        assert report.passed, report.summary()


def test_single_story_profile_is_unchanged(de_profile, world):
    fs = _build(load_profile("de_b2_c1", OVERVIEW_PROFILES), Editor(_picks("a", "b", "c"))).model_copy(update={"stories": []})
    assert D.expand_profile(de_profile, fs) is de_profile


class CountingMock(MockProvider):
    def __init__(self, *args):
        super().__init__(*args)
        self.users = []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.users.append((next(iter(schema["properties"])), user))
        if "story_text" in schema["properties"]:
            text = f"Neu geschrieben{len(self.users)} " if "YOUR LAST VERSION" in user else ""
            return json.dumps({"story_text": text + " ".join(f"w{len(self.users)}x{chr(97 + j % 26)}" for j in range(60)) + "."})
        return super().generate_json(system, user, schema=schema, temperature=temperature)


def _failing(profile, fs, script, quote):
    issue = QAIssue(code="unsupported_claim", message="wrong", detail={"quote": quote})
    return run_qa(profile, fs, script).model_copy(update={"issues": [issue], "passed": False})


def test_only_the_failing_story_is_rewritten_then_dropped(profile, world):
    fs = _build(profile, Editor(_picks("a", "b", "c", "d", "e")))
    llm = CountingMock(profile, profile.level("B2"), fs)
    writer = OverviewWriter(profile, "B2", fs, llm)
    script = writer.write()
    assert [k for k, _ in llm.users] == ["story_text"] * 5 + ["title"]
    # every story is written from its own articles only
    assert "Titel C" in llm.users[2][1] and "Titel B" not in llm.users[2][1]
    assert script.section("hook").text.count("Meldung") == 5

    revised = writer.revise(script, _failing(writer.profile, fs, script, script.section("news_2").text[:40]))
    changed = [s.id for s, t in zip(script.sections, revised.sections) if s.text != t.text]
    assert changed == ["news_2"]

    final = writer.revise(revised, _failing(writer.profile, fs, revised, " ".join(revised.section("news_2").text.split()[:6])), drop=True)
    assert [s.label for s in final.sections][1:5] == ["Meldung A", "Meldung C", "Meldung D", "Meldung E"]
    assert "Meldung B" not in final.section("hook").text and "2" not in [s.url[-1] for s in final.sources]
    assert "Titel B" not in writer.fs.source_text
    # Sections, sources and facts are consistent again (the mock texts are just short).
    assert {i.code for i in run_qa(writer.profile, writer.fs, final).issues} <= {"word_count"}


def test_loaded_sentence_is_replaced_and_only_copied_stories_are_rewritten(profile, world):
    fs = _build(profile, Editor(_picks("a", "b", "c", "d", "e")))
    llm = CountingMock(profile, profile.level("B2"), fs)
    writer = OverviewWriter(profile, "B2", fs, llm)
    script = writer.write()
    text = "Ein brutaler Sturm traf Cali. Zwei Straßen sind gesperrt. Es gab schlimme Szenen."
    script.section("news_2").text = text
    script.section("news_4").text = "Text zu 4 mit 400 Personen. Alle sind da."  # copied from the article
    issues = [QAIssue(code="not_neutral", message="", detail={"quote": "Ein brutaler Sturm traf Cali.", "neutral_version": "Ein Sturm traf Cali"}),
              QAIssue(code="not_neutral", message="", detail={"quote": "Es gab schlimme Szenen.", "neutral_version": ""}),
              QAIssue(code="source_overlap", message="", detail={"excerpts": []})]
    report = run_qa(writer.profile, fs, script).model_copy(update={"issues": issues, "passed": False})
    llm.users.clear()
    revised = writer.revise(script, report, drop=True)
    assert len(revised.sections) == len(script.sections)  # nothing dropped before the last round
    assert revised.section("news_2").text == "Ein Sturm traf Cali. Zwei Straßen sind gesperrt."
    rewritten = [u for k, u in llm.users if k == "story_text"]
    assert len(rewritten) == 1 and '"text zu 4 mit 400 personen"' in rewritten[0].casefold()


def test_verified_sentences_are_not_checked_again(de_profile):
    from conftest import make_factsheet

    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2")
    llm, seen = CountingMock(de_profile, de_profile.level("B2"), fs), set()
    assert check_facts(de_profile, fs, script, llm, verified=seen) == [] and seen
    n = len(llm.users)
    assert check_facts(de_profile, fs, script, llm, verified=seen) == [] and len(llm.users) == n


def test_digest_needs_exactly_one_story_section(tmp_path):
    text = (OVERVIEW_PROFILES / "de_b2_c1.yaml").read_text(encoding="utf-8").replace("      per_story: true\n", "")
    (tmp_path / "de_b2_c1.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="per_story"):
        load_profile("de_b2_c1", tmp_path)


def test_neutrality_findings_fail_qa(de_profile):
    from conftest import make_factsheet

    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", title="Ein Skandal.")
    exercises = de_profile.episode.sections[2].id
    news_only = de_profile.episode.model_copy(update={"sections": [
        s.model_copy(update={"visual": "story"}) if s.id != exercises else s for s in de_profile.episode.sections]})
    de_profile = de_profile.model_copy(update={"episode": news_only})
    script = script.model_copy(update={"sections": [
        s.model_copy(update={"text": "Eine Übung."}) if s.id == exercises else s for s in script.sections]})

    class Checker:
        def generate_json(self, system, user, *, schema=None, temperature=0.7):
            assert "[1] Ein Skandal." in user and "Eine Übung." not in user
            return json.dumps({"findings": [{"n": 1, "problem": "loaded word", "neutral_version": "Ein Fall."},
                                            {"n": 9999, "problem": "no such sentence", "neutral_version": ""}]})

    report = apply_findings(run_qa(de_profile, fs, script), check_neutrality(de_profile, script, Checker()))
    assert not report.passed and [i.code for i in report.issues].count("not_neutral") == 1
    assert "Ein Fall." in report.issues[-1].message


def test_exercises_must_contain_the_word_and_a_literal_answer(profile, world):
    fs = _build(profile, Editor(_picks("a", "b", "c")))
    writer = OverviewWriter(profile, "B2", fs, MockProvider(profile, profile.level("B2"), fs))
    writer.write()
    good = writer._language
    assert writer._language_problems(good) == []
    word = good.words[0].model_copy(update={"term": "der Verstoß", "explanation": "Ein Verstoß ist ein Fehler.",
                                            "example": "Der rote Drache fliegt."})
    question = good.questions[0].model_copy(update={"answer": "steht nirgends"})
    bad = good.model_copy(update={"words": [word, *good.words[1:]], "questions": [question, *good.questions[1:]]})
    problems = writer._language_problems(bad)
    assert len(problems) == 2 and "Drache" in problems[0] and "nirgends" in problems[1]


def test_shipped_profile_is_news_only(world):
    shipped = load_profile("de_b2_c1", SHIPPED_PROFILES)
    world["items"] = _items(9)
    fs = _build(shipped, Editor(_picks(*"abcdefgh")))
    llm = CountingMock(shipped, shipped.level("B2"), fs)
    writer = OverviewWriter(shipped, "B2", fs, llm)
    script = writer.write()
    assert run_qa(writer.profile, fs, script).passed
    assert {k for k, _ in llm.users} == {"story_text"}  # no exercises requested
    assert not script.vocabulary and not script.comprehension_questions
    assert [s.id for s in script.sections] == ["hook", *(f"news_{i}" for i in range(1, 9)), "closing"]
    hook = script.section("hook").text
    assert all(f"Meldung {x}." in hook for x in "ABCDEFGH")  # every headline is read out
    assert hook.endswith(shipped.episode.digest.spoken.transition) and "2026" in script.section("closing").text
