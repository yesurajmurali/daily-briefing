"""Chunked per-section TTS -> one MP3, one time-shifted SRT, exact chapter marks.

Provider per (profile, level): ``$<level.tts_provider_env>`` -> ``$TTS_PROVIDER``
-> ``edge``. Each section is synthesized separately, probed with ffprobe,
concatenated with FFmpeg (plus a short pause), and its captions are shifted
by the cumulative offset, so chapter timestamps are exact.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
from pydantic import BaseModel

from .config import LevelConfig, ProfileConfig
from .media import MediaError, probe_duration, run_ffmpeg
from .models import BriefingScript

log = logging.getLogger(__name__)

GLOBAL_PROVIDER_ENV = "TTS_PROVIDER"
DEFAULT_PROVIDER = "edge"
MIN_CHAPTER_S = 10.0  # YouTube: every chapter >= 10 s
MOCK_WORDS_PER_SECOND = 2.3  # ~140 wpm


class TTSError(RuntimeError):
    pass


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


class ChapterMark(BaseModel):
    section_id: str
    label: str
    start_s: float

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.start_s)


class TTSResult(BaseModel):
    audio_path: Path
    srt_path: Path
    duration_s: float
    chapters: list[ChapterMark]
    provider: str
    voice: str
    cues: list[Cue] = []
    sentences: list[Cue] = []  # unsplit, for the translation


# --------------------------------------------------------------------------- #
# Time & SRT helpers
# --------------------------------------------------------------------------- #


def format_timestamp(seconds: float) -> str:
    """YouTube chapter format: M:SS / MM:SS, or H:MM:SS past an hour."""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _srt_time(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_srt(cues: list[Cue]) -> str:
    blocks = [f"{i}\n{_srt_time(c.start)} --> {_srt_time(c.end)}\n{c.text}\n" for i, c in enumerate(cues, start=1)]
    return "\n".join(blocks)


def _wrap_two_lines(text: str, max_chars: int) -> str:
    """Break a cue into at most two balanced lines."""
    if len(text) <= max_chars // 2:
        return text
    words, best, best_diff = text.split(), text, len(text)
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if abs(len(a) - len(b)) < best_diff:
            best, best_diff = f"{a}\n{b}", abs(len(a) - len(b))
    return best


def split_long_cue(cue: Cue, max_chars: int) -> list[Cue]:
    """Split a long sentence cue into readable chunks, timing by character share."""
    text = " ".join(cue.text.split())
    if len(text) <= max_chars:
        return [Cue(cue.start, cue.end, _wrap_two_lines(text, max_chars))]
    chunks, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > max_chars:
            chunks.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    total_chars = sum(len(c) for c in chunks)
    out, t = [], cue.start
    for chunk in chunks:
        dur = (cue.end - cue.start) * len(chunk) / total_chars
        out.append(Cue(t, t + dur, _wrap_two_lines(chunk, max_chars)))
        t += dur
    return out


def without_overlaps(cues: list[Cue]) -> list[Cue]:
    """End every cue when the next one starts; overlapping captions would be stacked on screen."""
    cues = sorted(cues, key=lambda c: c.start)
    ends = [min(c.end, following.start) for c, following in zip(cues, cues[1:])] + [c.end for c in cues[-1:]]
    return [Cue(c.start, end, c.text) for c, end in zip(cues, ends) if end > c.start]


_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def estimate_cues(text: str, duration: float) -> list[Cue]:
    """Sentence cues timed proportionally to characters (mock / fallback)."""
    sentences = [s for s in _SENTENCE.split(text.strip()) if s]
    total = sum(len(s) for s in sentences) or 1
    cues, t = [], 0.0
    for s in sentences:
        d = duration * len(s) / total
        cues.append(Cue(t, t + d, s))
        t += d
    return cues


# --------------------------------------------------------------------------- #
# Providers: synthesize(text, out_mp3) -> cues relative to the clip start
# --------------------------------------------------------------------------- #


class TTSProvider(Protocol):
    name: str
    voice: str

    def synthesize(self, text: str, out_path: Path) -> list[Cue]: ...


class EdgeTTSProvider:
    name = "edge"

    def __init__(self, voice: str, rate: str = "+0%"):
        self.voice, self._rate = voice, rate

    async def _run(self, text: str, out_path: Path) -> list[Cue]:
        import edge_tts

        communicate = edge_tts.Communicate(text, self.voice, rate=self._rate, boundary="SentenceBoundary")
        cues: list[Cue] = []
        with out_path.open("wb") as fh:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    fh.write(chunk["data"])
                elif chunk["type"] in ("SentenceBoundary", "WordBoundary"):
                    start = chunk["offset"] / 1e7  # 100-ns ticks
                    cues.append(Cue(start, start + chunk["duration"] / 1e7, chunk["text"]))
        return cues

    def synthesize(self, text: str, out_path: Path) -> list[Cue]:
        try:
            cues = asyncio.run(self._run(text, out_path))
        except Exception as exc:  # edge-tts raises various aiohttp/websocket errors
            raise TTSError(f"edge-tts failed ({self.voice}): {exc!r}") from exc
        if not out_path.exists() or out_path.stat().st_size == 0:
            raise TTSError("edge-tts returned no audio")
        return cues or estimate_cues(text, probe_duration(out_path))


class ElevenLabsProvider:
    name = "elevenlabs"
    URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps"

    def __init__(self, api_key: str, voice: str, model: str, client: httpx.Client | None = None):
        self.voice, self._key, self._model = voice, api_key, model
        self._client = client or httpx.Client(timeout=httpx.Timeout(180, connect=15))

    def synthesize(self, text: str, out_path: Path) -> list[Cue]:
        resp = self._client.post(
            self.URL.format(voice=self.voice),
            params={"output_format": "mp3_44100_128"},
            headers={"xi-api-key": self._key},
            json={"text": text, "model_id": self._model},
        )
        if resp.is_error:
            raise TTSError(f"ElevenLabs HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        out_path.write_bytes(base64.b64decode(data["audio_base64"]))
        return self._cues_from_alignment(text, data.get("alignment") or {}) or estimate_cues(text, probe_duration(out_path))

    @staticmethod
    def _cues_from_alignment(text: str, alignment: dict) -> list[Cue]:
        chars = alignment.get("characters") or []
        starts = alignment.get("character_start_times_seconds") or []
        ends = alignment.get("character_end_times_seconds") or []
        if not chars or len(chars) != len(starts) or len(chars) != len(ends):
            return []
        cues, buf, t0 = [], [], None
        for ch, s, e in zip(chars, starts, ends):
            if t0 is None and not ch.isspace():
                t0 = s
            buf.append(ch)
            if ch in ".!?…" and t0 is not None:
                cues.append(Cue(t0, e, "".join(buf).strip()))
                buf, t0 = [], None
        if t0 is not None and "".join(buf).strip():
            cues.append(Cue(t0, ends[-1], "".join(buf).strip()))
        return cues


class MockTTSProvider:
    """Silent audio sized to the text (~140 wpm). Needs FFmpeg, no network."""

    name = "mock"

    def __init__(self, voice: str = "mock"):
        self.voice = voice

    def synthesize(self, text: str, out_path: Path) -> list[Cue]:
        duration = max(len(text.split()) / MOCK_WORDS_PER_SECOND, 1.0)
        run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", f"{duration:.3f}",
                    "-c:a", "libmp3lame", "-b:a", "48k", str(out_path)])
        return estimate_cues(text, duration)


def resolve_provider_name(level: LevelConfig) -> str:
    return (os.getenv(level.tts_provider_env) or os.getenv(GLOBAL_PROVIDER_ENV) or DEFAULT_PROVIDER).lower()


def get_tts_provider(level: LevelConfig, name: str | None = None) -> TTSProvider:
    name = (name or resolve_provider_name(level)).lower()
    if name == "edge":
        return EdgeTTSProvider(level.tts_voice, rate=level.speech_rate or os.getenv("EDGE_TTS_RATE") or "+0%")
    if name == "elevenlabs":
        key = os.getenv("ELEVENLABS_API_KEY")
        voice = os.getenv(level.elevenlabs_voice_env) or os.getenv("ELEVENLABS_VOICE")
        if not key or not voice:
            raise TTSError(f"elevenlabs needs ELEVENLABS_API_KEY and {level.elevenlabs_voice_env} (or ELEVENLABS_VOICE)")
        return ElevenLabsProvider(key, voice, os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5"))
    if name == "mock":
        return MockTTSProvider()
    raise TTSError(f"unknown TTS provider {name!r} (edge|elevenlabs|mock)")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def _concat(parts: list[Path], out_path: Path, pause_s: float) -> None:
    """Concatenate clips (any sample rate) with a pause after each but the last."""
    inputs: list[str] = []
    filters: list[str] = []
    for i, part in enumerate(parts):
        inputs += ["-i", str(part)]
        pad = f",apad=pad_dur={pause_s}" if pause_s and i < len(parts) - 1 else ""
        filters.append(f"[{i}:a]aresample=24000,aformat=sample_fmts=fltp:channel_layouts=mono{pad}[a{i}]")
    graph = ";".join(filters) + ";" + "".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[out]"
    run_ffmpeg([*inputs, "-filter_complex", graph, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "128k", str(out_path)])


def validate_chapters(chapters: list[ChapterMark], total_s: float) -> None:
    if len(chapters) < 3:
        raise TTSError("YouTube chapters need at least 3 entries")
    if chapters[0].start_s != 0.0:
        raise TTSError("first chapter must start at 00:00")
    bounds = [c.start_s for c in chapters] + [total_s]
    for chapter, (a, b) in zip(chapters, zip(bounds, bounds[1:])):
        if b - a < MIN_CHAPTER_S:
            raise TTSError(f"chapter {chapter.section_id!r} lasts {b - a:.1f}s (< {MIN_CHAPTER_S:.0f}s required)")


def synthesize_script(
    profile: ProfileConfig,
    script: BriefingScript,
    out_dir: Path,
    *,
    provider: TTSProvider | None = None,
) -> TTSResult:
    level = profile.level(script.level_id)
    provider = provider or get_tts_provider(level)
    out_dir.mkdir(parents=True, exist_ok=True)
    pause = profile.episode.section_pause_s
    max_chars = profile.render.caption_max_chars

    parts: list[Path] = []
    cues: list[Cue] = []
    sentences: list[Cue] = []
    chapters: list[ChapterMark] = []
    offset = 0.0
    for i, section in enumerate(script.sections):
        part = out_dir / f"section_{i:02d}_{section.id}.mp3"
        log.info("[%s] TTS %s (%s/%s, %d words)", level.id, section.id, provider.name, provider.voice, section.word_count)
        section_cues = provider.synthesize(section.text, part)
        duration = probe_duration(part)
        chapters.append(ChapterMark(section_id=section.id, label=section.label, start_s=round(offset, 3)))
        for cue in section_cues:
            end = min(cue.end, duration)
            if end <= cue.start:
                continue
            sentences.append(Cue(cue.start + offset, end + offset, " ".join(cue.text.split())))
            for piece in split_long_cue(Cue(cue.start, end, cue.text), max_chars):
                cues.append(Cue(piece.start + offset, piece.end + offset, piece.text))
        parts.append(part)
        offset += duration + (pause if i < len(script.sections) - 1 else 0.0)

    audio = out_dir / "audio.mp3"
    _concat(parts, audio, pause)
    total = probe_duration(audio)
    if abs(total - offset) > 1.5:
        log.warning("concatenated duration %.2fs differs from summed %.2fs", total, offset)
    validate_chapters(chapters, total)

    cues = without_overlaps(cues)
    srt = out_dir / "captions.srt"
    srt.write_text(format_srt(cues), encoding="utf-8")
    return TTSResult(audio_path=audio, srt_path=srt, duration_s=total, chapters=chapters,
                     provider=provider.name, voice=provider.voice, cues=cues,
                     sentences=sentences)


__all__ = [
    "ChapterMark", "Cue", "TTSError", "TTSResult", "MediaError",
    "format_srt", "format_timestamp", "get_tts_provider", "synthesize_script", "validate_chapters",
]
