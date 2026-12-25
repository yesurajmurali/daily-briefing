"""What is on screen when: drawn scenes for the news, text cards for the exercises.

``plan_scenes`` asks the LLM once per story for scene descriptions that follow
the script. ``build_timeline`` places the finished pictures and cards on one
level's audio, using the caption timing to switch when something is mentioned.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .cards import CardMaker
from .config import ProfileConfig
from .models import BriefingScript
from .scripts import LLMProvider, ScriptGenerationError, strict_object, strip_fence
from .tts import TTSResult

log = logging.getLogger(__name__)

MIN_SLIDE_S = 4.0
HEADLINE_S = 4.0  # headline card before the pictures of a story

# Generic pictures, used where the LLM planned too few scenes.
BEATS = [
    "establishing wide shot of the setting of the story",
    "the people affected, shown as generic anonymous characters",
    "a symbolic object that represents the core issue",
    "a close-up detail that explains how it works",
    "a contrast between two viewpoints, shown visually",
    "everyday life impact on ordinary people",
    "decision-makers at a meeting table, anonymous figures",
    "a calm reflective scene",
    "a forward-looking scene hinting at what happens next",
]

_STR = {"type": "string"}
SCENES_SCHEMA = strict_object(
    scenes={"type": "array", "items": strict_object(section_id=_STR, quote=_STR, description=_STR)},
)


class Scene(BaseModel):
    section_id: str
    quote: str = ""  # words from the script at which the picture appears
    description: str


class ScenePlan(BaseModel):
    scenes: list[Scene]


@dataclass(frozen=True)
class Slide:
    start: float
    end: float
    image: Path
    moving: bool  # Ken Burns for pictures, still for text


# --------------------------------------------------------------------------- #
# Scene planning
# --------------------------------------------------------------------------- #


def scene_counts(profile: ProfileConfig, script: BriefingScript) -> dict[str, int]:
    """Share ``shared_panels`` between the picture sections by length (at least one each)."""
    ids = [s.id for s in profile.episode.sections if s.visual in ("scenes", "story") and script.section(s.id)]
    words = {i: max(script.section(i).word_count, 1) for i in ids}
    counts = {i: 1 for i in ids}
    for _ in range(profile.episode.shared_panels - len(ids)):
        neediest = max(ids, key=lambda i: words[i] / counts[i], default=None)
        if neediest is None:
            break
        counts[neediest] += 1
    return counts


def build_prompts(script: BriefingScript, counts: dict[str, int]) -> tuple[str, str]:
    system = """You are the picture editor of an educational news video. Plan the cartoon illustrations.

For each section, return exactly the requested number of scenes, in the order of the narration, spread over the whole section.
- "section_id": the id of the section.
- "quote": 3 to 6 consecutive words copied exactly from that section, where the picture should appear.
- "description": one or two sentences in English for an image generator: setting, objects, what anonymous people do, light and mood.
  Show the concrete thing being said at that moment: the place, vehicle, building or action that is named.
  Every scene must look clearly different from the others (vary place, distance and subject).

Before you write, work out what the story is really about, and stay consistent with it in every scene:
- Show each object as exactly what it is in the story. Never swap it for a similar one that would mislead viewers
  (a passenger plane instead of a military jet or a missile, a crowd at a party instead of a protest).
- In every section that reports news, the first scene shows its main event with the vehicles, objects or actions involved.
- Wars, attacks and disasters: a calm, neutral setting only (landscape, building, negotiation venue, relief trucks).
  No fighting, explosions, ruins or suffering people.
- Never suggest something the narration contradicts (no friendly meeting while one side refuses to answer).
- Match country, landscape and season.
- At most one scene in the whole list may be purely symbolic. No stock clichés: no hourglass, puzzle, light bulb,
  handshake, chess, lighthouse, closed door, coffee mug.

Rules for descriptions:
- Never name or describe real people. Write "a politician", "an officer", "a spokesperson" instead.
- Nothing that would carry writing: no text, signs, notebooks, open books, newspapers, phones, documents, maps, logos or flags.
- No blood, bodies or injured people.
- Do not add events that are not in the narration. For statements and reactions show the setting in which they are
  made (press room, ministry, summit hall, airbase), each time a different one.

Return ONLY a JSON object: {"scenes": [{"section_id": "...", "quote": "...", "description": "..."}]}"""
    user = "\n\n".join(f"SECTION {i} ({n} scenes)\n{script.section(i).text}" for i, n in counts.items())
    return system, user


def plan_scenes(profile: ProfileConfig, script: BriefingScript, provider: LLMProvider) -> list[Scene]:
    """Scenes in narration order, topped up with generic ones if the LLM returns too few."""
    counts = scene_counts(profile, script)
    system, user = build_prompts(script, counts)
    try:
        plan = ScenePlan.model_validate_json(
            strip_fence(provider.generate_json(system, user, schema=SCENES_SCHEMA, temperature=0.6)))
    except (ScriptGenerationError, ValidationError) as exc:
        log.warning("scene planning failed, using generic pictures: %s", exc)
        plan = ScenePlan(scenes=[])
    scenes: list[Scene] = []
    for section_id, n in counts.items():
        own = [s for s in plan.scenes if s.section_id == section_id and s.description.strip()][:n]
        while len(own) < n:
            beat = BEATS[(len(scenes) + len(own)) % len(BEATS)]
            own.append(Scene(section_id=section_id, description=f"{beat}, for a story about: {script.title}"))
        scenes += own
    return scenes


def load_or_plan_scenes(profile: ProfileConfig, script: BriefingScript, provider: LLMProvider, cache: Path) -> list[Scene]:
    """Plan once per story, so that every level and every re-run shares the same pictures."""
    if cache.is_file():
        try:
            return ScenePlan.model_validate_json(cache.read_text(encoding="utf-8")).scenes
        except ValidationError:
            log.warning("ignoring unreadable scene plan %s", cache)
    scenes = plan_scenes(profile, script, provider)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(ScenePlan(scenes=scenes).model_dump_json(indent=2), encoding="utf-8")
    return scenes


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #

_SENTENCE_START = re.compile(r"(?<!\d)[.!?…][\"“”»)]*\s+")


class SectionClock:
    """Maps positions in a section's spoken text to seconds, from its captions."""

    def __init__(self, tts: TTSResult, index: int):
        self.start = tts.chapters[index].start_s
        last = index + 1 >= len(tts.chapters)
        self.end = tts.duration_s if last else tts.chapters[index + 1].start_s
        self.text = ""
        self._spans: list[tuple[int, int, float, float]] = []
        for cue in tts.cues:
            # Compare the middle: neighbouring cues may touch the section border.
            if not self.start <= (cue.start + cue.end) / 2 < self.end:
                continue
            words = " ".join(cue.text.split())
            self.text += " " if self.text else ""
            self._spans.append((len(self.text), len(self.text) + len(words), cue.start, cue.end))
            self.text += words
        self._sentences = [0, *(m.end() for m in _SENTENCE_START.finditer(self.text))]

    def time_at(self, pos: int) -> float:
        for a, b, start, end in self._spans:
            if pos < b:
                share = max(pos - a, 0) / max(b - a, 1)
                return min(max(start + (end - start) * share, self.start), self.end)
        return self.end

    def sentence_start(self, pos: int) -> int:
        return max((s for s in self._sentences if s <= pos), default=0)

    def next_sentence(self, pos: int) -> int | None:
        return next((s for s in self._sentences if s >= pos and s < len(self.text)), None)

    def find(self, phrase: str, after: int = 0) -> tuple[int, int] | None:
        words = re.findall(r"\w+", phrase)
        if not words:
            return None
        pattern = r"\b" + r"\W+".join(map(re.escape, words)) + r"\b"
        m = re.compile(pattern, re.IGNORECASE).search(self.text, after)
        return m.span() if m else None

    def find_term(self, term: str, after: int) -> tuple[int, int] | None:
        """The whole term, else its longest word (articles may be inflected)."""
        words = re.findall(r"\w+", term)
        return self.find(term, after) or (self.find(max(words, key=len), after) if words else None)

    def find_sequence(self, phrases: list[str]) -> list[tuple[int, int] | None]:
        """Where each phrase is discussed, in order. A sentence that only lists them does not count."""
        best: list[tuple[int, int] | None] = [None] * len(phrases)
        after = 0
        for _ in range(4):
            found, pos = [], after
            for phrase in phrases:
                span = self.find_term(phrase, pos)
                found.append(span)
                pos = span[1] if span else pos
            hits = [s for s in found if s]
            if not hits:
                break
            starts = [self.sentence_start(s[0]) for s in hits]
            if len(set(starts)) == len(starts):
                if len(hits) > sum(s is not None for s in best):
                    best = found
                break
            following = self.next_sentence(hits[0][1])
            if following is None:
                break
            after = following
        return best


# --------------------------------------------------------------------------- #
# Timeline
# --------------------------------------------------------------------------- #

Mark = tuple[float, Path, bool]


def _scene_marks(clock: SectionClock, scenes: list[tuple[Scene, Path]], start: float | None = None) -> list[Mark]:
    """The first picture opens the section; the others are spread evenly and move to their quote if it is near."""
    begin = clock.start if start is None else start
    times: list[float | None] = [begin]
    pos, slot = 0, (clock.end - begin) / len(scenes)
    for i, (scene, _) in enumerate(scenes[1:], start=1):
        span = clock.find(scene.quote, pos)
        t = clock.time_at(clock.sentence_start(span[0])) if span else None
        known = max(x for x in times if x is not None)
        near = span and abs(t - (begin + i * slot)) <= 0.4 * slot
        if near and known + MIN_SLIDE_S <= t <= clock.end - MIN_SLIDE_S:
            times.append(t)
            pos = span[1]
        else:
            times.append(None)
    for i, t in enumerate(times):
        if t is None:
            j = next((k for k in range(i, len(times)) if times[k] is not None), len(times))
            right = times[j] if j < len(times) else clock.end
            times[i] = times[i - 1] + (right - times[i - 1]) / (j - i + 1)
    return [(t, path, True) for t, (_, path) in zip(times, scenes)]


def _vocabulary_marks(clock: SectionClock, script: BriefingScript, cards: CardMaker) -> list[Mark]:
    items = script.vocabulary
    overview = cards.vocab_list(items)
    marks: list[Mark] = [(clock.start, overview, False)]
    spans = clock.find_sequence([v.term for v in items])
    for i, (item, span) in enumerate(zip(items, spans)):
        if span:
            marks.append((clock.time_at(clock.sentence_start(span[0])), cards.vocab(item, i, len(items)), False))
    # After the last example, show all words again (e.g. during the grammar part).
    last = next((i for i in range(len(items) - 1, -1, -1) if spans[i]), None)
    example = clock.find(items[last].example, spans[last][1]) if last is not None else None
    following = clock.next_sentence(example[1]) if example else None
    if following is not None:
        marks.append((clock.time_at(following), overview, False))
    return marks


def _question_marks(clock: SectionClock, script: BriefingScript, cards: CardMaker) -> list[Mark]:
    questions = script.comprehension_questions
    overview = cards.question_list(questions)
    marks: list[Mark] = [(clock.start, overview, False)]
    pos = 0
    for i, question in enumerate(questions):
        span = clock.find(question, pos)
        if span:
            pos = span[1]
            marks.append((clock.time_at(clock.sentence_start(span[0])), cards.question(question, i, len(questions)), False))
    following = clock.next_sentence(pos) if pos else None
    if following is not None:
        marks.append((clock.time_at(following), overview, False))
    return marks


def _phrase_mark(clock: SectionClock, script: BriefingScript, cards: CardMaker) -> list[Mark]:
    spans = [s for s in (clock.find(p) for p in script.redemittel) if s]
    if not spans:
        return []
    return [(clock.time_at(clock.sentence_start(min(spans)[0])), cards.phrases(script.redemittel), False)]


def _slides(marks: list[Mark], end: float) -> list[Slide]:
    """Turn start marks into gapless slides; a mark followed too soon by another is dropped."""
    marks = sorted(marks, key=lambda m: m[0])
    kept: list[Mark] = []
    for i, mark in enumerate(marks):
        following = marks[i + 1][0] if i + 1 < len(marks) else end
        if following - mark[0] >= 1.5 or (i + 1 == len(marks) and not kept):
            kept.append(mark)
    if not kept:
        kept = marks[-1:]
    first = marks[0][0]
    starts = [first, *(m[0] for m in kept[1:])]
    ends = [*starts[1:], end]
    return [Slide(a, b, path, moving) for a, b, (_, path, moving) in zip(starts, ends, kept)]


def build_timeline(
    profile: ProfileConfig,
    script: BriefingScript,
    tts: TTSResult,
    scenes: list[tuple[Scene, Path]],
    cards: CardMaker,
) -> list[Slide]:
    visuals = {s.id: s.visual for s in profile.episode.sections}
    headlines = [s.label for s in script.sections if visuals.get(s.id) == "story"]
    story_no = 0
    slides: list[Slide] = []
    for index, section in enumerate(script.sections):
        clock = SectionClock(tts, index)
        visual = visuals.get(section.id, "scenes")
        if visual in ("headlines", "closing") and headlines:
            slides += _slides([(clock.start, cards.headline_list(headlines), False)], clock.end)
            continue
        if visual == "vocabulary" and script.vocabulary:
            marks = _vocabulary_marks(clock, script, cards)
        elif visual == "questions" and script.comprehension_questions:
            marks = _question_marks(clock, script, cards)
        else:
            own = [(s, p) for s, p in scenes if s.section_id == section.id] or scenes[:1]
            phrases = _phrase_mark(clock, script, cards)
            if visual == "story":
                card = cards.headline(section.label, story_no, len(headlines))
                story_no += 1
                marks = [(clock.start, card, False), *_scene_marks(clock, own, clock.start + HEADLINE_S)]
            else:
                marks = _scene_marks(clock, own)
            if phrases:  # the phrases stay on screen until the section ends
                marks = [m for m in marks if m[0] < phrases[0][0]] + phrases
        slides += _slides(marks, clock.end)
    return slides
