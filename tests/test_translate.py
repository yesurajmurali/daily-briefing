from __future__ import annotations

import json

import pytest

from dailybriefing.render import build_overlay_filter
from dailybriefing.scripts import ScriptGenerationError
from dailybriefing.translate import translate, translate_cues
from dailybriefing.tts import Cue


@pytest.fixture
def profile(de_profile):
    return de_profile.model_copy(update={"render": de_profile.render.model_copy(update={"translation": "English"})})


class Translator:
    def __init__(self, *answers):
        self.answers, self.users = list(answers), []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        assert "English" in system
        self.users.append(user)
        return json.dumps({"translations": [{"n": n, "text": t} for n, t in self.answers.pop(0).items()]})


def test_numbers_must_survive_the_translation(profile):
    llm = Translator({1: "7,400 flights were late.", 2: "It cost 5 euros."}, {1: "It cost 3.5 euros."})
    lines = translate(profile, ["7.400 Flüge waren verspätet.", "Es kostete 3,5 Euro."], llm)
    assert lines == {"7.400 Flüge waren verspätet.": "7,400 flights were late.", "Es kostete 3,5 Euro.": "It cost 3.5 euros."}
    assert llm.users[1] == "[1] Es kostete 3,5 Euro."  # only the wrong one is asked again


def test_too_many_missing_translations_fail(profile):
    with pytest.raises(ScriptGenerationError, match="0 of 1"):
        translate(profile, ["Hallo."], Translator({}, {}, {}))


def test_translation_keeps_the_sentence_timing(profile):
    long = "word " * 50
    cues = translate_cues(profile, [Cue(0, 2.1, "Eins."), Cue(2, 8, "Zwei.")], Translator({1: "One.", 2: long}))
    assert cues[0] == Cue(0, 2, "One.") and cues[-1].end == pytest.approx(8)
    assert all(len(c.text) <= 180 and a.end <= c.start + 1e-9 for a, c in zip(cues, cues[1:]))


def test_second_subtitle_line_is_smaller_and_below(profile):
    level = profile.level("B2")
    both = build_overlay_filter(profile, level, "X", translation=True)
    assert "translation.srt" in both and both.index("FontSize=16") < both.index("FontSize=11")
    assert "translation.srt" not in build_overlay_filter(profile, level, "X")
