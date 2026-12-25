from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_factsheet, make_script
from PIL import Image

from dailybriefing.cards import CardMaker
from dailybriefing.models import ScriptSection, VocabItem
from dailybriefing.render import resolve_font
from dailybriefing.scripts import LLMUnavailableError
from dailybriefing.storyboard import Scene, SectionClock, build_timeline, load_or_plan_scenes, plan_scenes, scene_counts
from dailybriefing.tts import ChapterMark, TTSResult, estimate_cues, Cue

SECTION_S = 60.0
TEXTS = {
    "hook": "Willkommen zur Folge. Heute geht es um einen Radweg. Danach folgen die Wörter.",
    "main_story": "Die Stadt eröffnete am 12. März den Weg. Viele Menschen nutzen ihn. Die Bürgermeisterin freut sich sehr.",
    "vocab_and_grammar": "Wir lernen zwei Wörter: der Radweg und nutzen. Zuerst kommt der Radweg. Beispiel: Der Radweg ist neu. "
                         "Dann kommt das Verb nutzen. Beispiel: Wir nutzen den Weg. Nun zur Grammatik mit vielen Regeln.",
    "context_and_debate": "Es gibt Fragen. Manche sind dafür. Andere sind dagegen.",
    "comprehension_check": "Nun prüfen wir das Hören. Erstens: Was wurde eröffnet? Zweitens: Wer freut sich? Denken Sie kurz nach.",
}


class FakeLLM:
    name = "fake"

    def __init__(self, scenes=None, error=None):
        self.scenes, self.error, self.calls = scenes, error, 0

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.calls += 1
        if self.error:
            raise self.error
        return json.dumps({"scenes": self.scenes})


@pytest.fixture
def script(de_profile):
    sections = [ScriptSection(id=s.id, label=s.label, text=TEXTS[s.id]) for s in de_profile.episode.sections]
    return make_script(
        de_profile, make_factsheet(de_profile), "B2", sections=sections,
        vocabulary=[VocabItem(term="der Radweg", gloss="cycle path", example="Der Radweg ist neu."),
                    VocabItem(term="nutzen", gloss="to use", example="Wir nutzen den Weg.")],
        comprehension_questions=["Was wurde eröffnet?", "Wer freut sich?"])


@pytest.fixture
def tts(script):
    cues, chapters = [], []
    for i, s in enumerate(script.sections):
        chapters.append(ChapterMark(section_id=s.id, label=s.label, start_s=i * SECTION_S))
        cues += [Cue(c.start + i * SECTION_S, c.end + i * SECTION_S, c.text) for c in estimate_cues(s.text, SECTION_S)]
    return TTSResult(audio_path=Path("a"), srt_path=Path("s"), duration_s=len(chapters) * SECTION_S,
                     chapters=chapters, provider="mock", voice="mock", cues=cues)


@pytest.fixture
def cards(de_profile, tmp_path):
    font, _ = resolve_font(de_profile)
    return CardMaker(de_profile, de_profile.level("B2"), font, tmp_path / "cards")


def _names(slides, section):
    return [s.image.stem for s in slides if section * SECTION_S <= s.start < (section + 1) * SECTION_S]


def test_scene_counts_follow_section_length(de_profile, script):
    counts = scene_counts(de_profile, script)
    assert set(counts) == {"hook", "main_story", "context_and_debate"}  # card sections need no pictures
    assert sum(counts.values()) == de_profile.episode.shared_panels
    assert counts["main_story"] == max(counts.values())


def test_plan_is_filled_up_and_trimmed(de_profile, script):
    counts = scene_counts(de_profile, script)
    llm = FakeLLM([{"section_id": "hook", "quote": "q", "description": f"d{i}"} for i in range(50)]
                  + [{"section_id": "unknown", "quote": "q", "description": "x"}])
    scenes = plan_scenes(de_profile, script, llm)
    assert {i: sum(s.section_id == i for s in scenes) for i in counts} == counts
    assert scenes[0].description == "d0" and script.title in scenes[-1].description


def test_plan_survives_llm_failure_and_is_cached(de_profile, script, tmp_path):
    failing = FakeLLM(error=LLMUnavailableError("down"))
    assert len(plan_scenes(de_profile, script, failing)) == de_profile.episode.shared_panels
    llm, cache = FakeLLM([]), tmp_path / "x" / "scenes.json"
    first = load_or_plan_scenes(de_profile, script, llm, cache)
    assert load_or_plan_scenes(de_profile, script, llm, cache) == first and llm.calls == 1


def test_clock_ignores_dates_as_sentence_ends(tts):
    clock = SectionClock(tts, 1)
    a, _ = clock.find("März")
    assert clock.sentence_start(a) == 0
    assert clock.time_at(clock.find("Viele Menschen")[0]) > clock.start


def test_timeline_is_gapless_and_follows_speech(de_profile, script, tts, cards):
    scenes = [(Scene(section_id="hook", quote="", description="a"), Path("hook0.png")),
              (Scene(section_id="main_story", quote="", description="b"), Path("main0.png")),
              (Scene(section_id="main_story", quote="Viele Menschen nutzen", description="c"), Path("main1.png")),
              (Scene(section_id="main_story", quote="not in the text", description="d"), Path("main2.png"))]
    slides = build_timeline(de_profile, script, tts, scenes, cards)
    assert slides[0].start == 0 and slides[-1].end == tts.duration_s
    assert all(a.end == b.start and a.end > a.start for a, b in zip(slides, slides[1:]))

    clock = SectionClock(tts, 1)
    assert _names(slides, 1) == ["main0", "main1", "main2"]
    main1 = next(s for s in slides if s.image.stem == "main1")
    assert main1.start == pytest.approx(clock.time_at(clock.find("Viele")[0]))
    # The sentence that only lists the words does not trigger the word cards.
    assert _names(slides, 2) == ["vocab_list", "vocab_00", "vocab_01", "vocab_list"]
    assert _names(slides, 3) == ["hook0"]  # no own picture: fall back to the first
    assert _names(slides, 4) == ["question_list", "question_00", "question_01", "question_list"]
    clock = SectionClock(tts, 2)
    vocab0 = next(s for s in slides if s.image.stem == "vocab_00")
    assert vocab0.start == pytest.approx(clock.time_at(clock.find("Zuerst")[0]))
    assert not vocab0.moving and main1.moving


def test_phrases_are_shown_until_the_section_ends(de_profile, script, tts, cards):
    script = script.model_copy(update={"redemittel": ["Manche sind dafür"]})
    slides = build_timeline(de_profile, script, tts, [(Scene(section_id="hook", description="a"), Path("p.png"))], cards)
    assert _names(slides, 3) == ["p", "phrases"]


def test_cards_shrink_long_text_into_the_frame(cards):
    long = "Donaudampfschifffahrtsgesellschaftskapitänsmützenabzeichen " * 6
    path = cards.vocab(VocabItem(term=long, gloss=long, example=long), 0, 1)
    image = Image.open(path)
    assert image.size == (1920, 1080)
    strip = image.crop((0, 890, 1920, 1080)).convert("L")  # caption area stays empty
    assert strip.getextrema()[1] < 60
