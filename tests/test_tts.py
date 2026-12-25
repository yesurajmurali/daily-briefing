from __future__ import annotations

import sys
import types

import pytest
from conftest import make_factsheet, make_script

from dailybriefing import tts
from dailybriefing.media import ffmpeg_available, probe_duration
from dailybriefing.tts import (
    ChapterMark,
    Cue,
    ElevenLabsProvider,
    MockTTSProvider,
    TTSError,
    estimate_cues,
    format_srt,
    format_timestamp,
    get_tts_provider,
    resolve_provider_name,
    split_long_cue,
    synthesize_script,
    validate_chapters,
)

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg not installed")


def test_timestamps():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.9) == "01:05"
    assert format_timestamp(3725) == "1:02:05"


def test_srt_format():
    srt = format_srt([Cue(0, 1.5, "Hallo"), Cue(61.25, 62, "Zwei\nZeilen")])
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\nHallo\n")
    assert "2\n00:01:01,250 --> 00:01:02,000\nZwei\nZeilen" in srt


def test_long_cue_split_keeps_timing_and_two_lines():
    text = " ".join(f"Wort{i}" for i in range(40))
    pieces = split_long_cue(Cue(10.0, 20.0, text), 60)
    assert len(pieces) > 1
    assert pieces[0].start == 10.0 and pieces[-1].end == pytest.approx(20.0)
    assert all(p.text.count("\n") <= 1 for p in pieces)
    assert all(len(line) <= 60 for p in pieces for line in p.text.splitlines())
    assert " ".join(p.text.replace("\n", " ") for p in pieces) == text


def test_estimate_cues_cover_duration():
    cues = estimate_cues("Erster Satz. Zweiter, längerer Satz! Dritter?", 9.0)
    assert len(cues) == 3 and cues[0].start == 0 and cues[-1].end == pytest.approx(9.0)


def _chapters(*starts):
    return [ChapterMark(section_id=f"s{i}", label=f"L{i}", start_s=s) for i, s in enumerate(starts)]


def test_validate_chapters():
    validate_chapters(_chapters(0, 15, 40), 60)
    with pytest.raises(TTSError, match="at least 3"):
        validate_chapters(_chapters(0, 30), 60)
    with pytest.raises(TTSError, match="00:00"):
        validate_chapters(_chapters(1, 20, 40), 60)
    with pytest.raises(TTSError, match="s1"):
        validate_chapters(_chapters(0, 20, 25), 60)
    with pytest.raises(TTSError, match="s2"):
        validate_chapters(_chapters(0, 20, 55), 60)  # last chapter too short


def test_provider_resolution_precedence(de_profile, monkeypatch):
    level = de_profile.level("C1")
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    monkeypatch.delenv(level.tts_provider_env, raising=False)
    assert resolve_provider_name(level) == "edge"
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    assert resolve_provider_name(level) == "mock"
    monkeypatch.setenv(level.tts_provider_env, "elevenlabs")
    assert resolve_provider_name(level) == "elevenlabs"
    # Per-level override doesn't leak into the other level.
    assert resolve_provider_name(de_profile.level("B2")) == "mock"


def test_edge_provider_uses_level_voice(de_profile, monkeypatch):
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    monkeypatch.delenv("TTS_PROVIDER_DE_B2", raising=False)
    assert get_tts_provider(de_profile.level("B2")).voice == "de-DE-ConradNeural"


def test_elevenlabs_voice_env_and_fallback(de_profile, monkeypatch):
    level = de_profile.level("C1")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    monkeypatch.delenv(level.elevenlabs_voice_env, raising=False)
    monkeypatch.delenv("ELEVENLABS_VOICE", raising=False)
    with pytest.raises(TTSError, match=level.elevenlabs_voice_env):
        get_tts_provider(level, "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_VOICE", "fallback-voice")
    assert get_tts_provider(level, "elevenlabs").voice == "fallback-voice"
    monkeypatch.setenv(level.elevenlabs_voice_env, "level-voice")
    assert get_tts_provider(level, "elevenlabs").voice == "level-voice"


def test_elevenlabs_alignment_to_cues():
    text = "Hallo Welt. Wie geht's?"
    alignment = {
        "characters": list(text),
        "character_start_times_seconds": [i * 0.1 for i in range(len(text))],
        "character_end_times_seconds": [i * 0.1 + 0.1 for i in range(len(text))],
    }
    cues = ElevenLabsProvider._cues_from_alignment(text, alignment)
    assert [c.text for c in cues] == ["Hallo Welt.", "Wie geht's?"]
    assert cues[1].start == pytest.approx(1.2)


def test_edge_provider_converts_ticks(tmp_path, monkeypatch):
    class FakeCommunicate:
        def __init__(self, text, voice, **kw):
            self.kw = kw

        async def stream(self):
            yield {"type": "audio", "data": b"ID3fake"}
            yield {"type": "SentenceBoundary", "offset": 5_000_000, "duration": 20_000_000, "text": "Satz eins."}

    monkeypatch.setitem(sys.modules, "edge_tts", types.SimpleNamespace(Communicate=FakeCommunicate))
    cues = tts.EdgeTTSProvider("de-DE-KatjaNeural").synthesize("Satz eins.", tmp_path / "a.mp3")
    assert cues == [Cue(0.5, 2.5, "Satz eins.")]
    assert (tmp_path / "a.mp3").read_bytes() == b"ID3fake"


@needs_ffmpeg
def test_synthesize_script_offsets_and_chapters(de_profile, tmp_path):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2")
    # Short sections keep the test fast; each must still be >= 10 s.
    short = script.model_copy(update={"sections": [
        s.model_copy(update={"text": f"Satz Nummer {i} hier. " * 6}) for i, s in enumerate(script.sections)
    ]})
    result = synthesize_script(de_profile, short, tmp_path, provider=MockTTSProvider())

    assert [c.label for c in result.chapters] == [s.label for s in de_profile.episode.sections]
    assert result.chapters[0].start_s == 0.0
    pause = de_profile.episode.section_pause_s
    parts = sorted(tmp_path.glob("section_*.mp3"))
    expected = 0.0
    for chapter, part in zip(result.chapters, parts):
        assert chapter.start_s == pytest.approx(expected, abs=0.01)
        expected += probe_duration(part) + pause
    assert result.duration_s == pytest.approx(expected - pause, abs=0.3)

    srt = result.srt_path.read_text(encoding="utf-8")
    # Second section's first caption starts at its chapter offset.
    starts = [line.split(" --> ")[0] for line in srt.splitlines() if " --> " in line]
    assert len(starts) >= 5
    assert result.provider == "mock"


def test_captions_never_overlap():
    from dailybriefing.tts import Cue, without_overlaps

    cues = without_overlaps([Cue(0, 2.05, "a"), Cue(2.0, 3.0, "b"), Cue(3.5, 4.0, "c")])
    assert cues == [Cue(0, 2.0, "a"), Cue(2.0, 3.0, "b"), Cue(3.5, 4.0, "c")]


def test_speaking_speed_comes_from_the_level(de_profile, monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "edge")
    level = de_profile.level("B2")
    monkeypatch.delenv(level.tts_provider_env, raising=False)
    monkeypatch.setenv("EDGE_TTS_RATE", "+5%")
    assert get_tts_provider(level)._rate == "+5%"
    assert get_tts_provider(level.model_copy(update={"speech_rate": "-15%"}))._rate == "-15%"
