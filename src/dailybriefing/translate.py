"""Second, smaller subtitle line: the spoken sentences translated for learners.

Translations are made sentence by sentence from the voice timing, so they stay
on screen exactly as long as the sentence is spoken.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from pydantic import BaseModel, ValidationError

from .config import ProfileConfig
from .scripts import LLMProvider, LLMUnavailableError, ScriptGenerationError, strict_object, strip_fence
from .tts import Cue, split_long_cue, without_overlaps

log = logging.getLogger(__name__)

MAX_CHARS = 180  # per cue, on two lines
BATCH = 40

TRANSLATION_SCHEMA = strict_object(
    translations={"type": "array", "items": strict_object(n={"type": "integer"}, text={"type": "string"})},
)


class _Line(BaseModel):
    n: int
    text: str


class _Lines(BaseModel):
    translations: list[_Line]


def _numbers(text: str) -> Counter[str]:
    """Numbers without separators and leading zeros, so "7.400" equals "7,400"."""
    return Counter(re.sub(r"\D", "", m).lstrip("0") or "0" for m in re.findall(r"\d(?:[\d.,]*\d)?", text))


def translate(profile: ProfileConfig, sentences: list[str], provider: LLMProvider, *, max_attempts: int = 3) -> dict[str, str]:
    """Translation per sentence. One whose numbers do not match the original is left out."""
    source, target = profile.language.name, profile.render.translation
    system = f"""Translate the numbered {source} subtitles of a neutral news video into {target}.
- Natural, simple {target}, as short as possible, one translation per number. Do not merge, split or skip lines.
- Exactly the same meaning: add nothing, leave nothing out, keep words of uncertainty ("probably", "according to").
- Numbers in digits stay in digits with the same value, written the {target} way. Names stay as they are, except for the usual
  {target} names of places and institutions.
Return ONLY a JSON object: {{"translations": [{{"n": 1, "text": "..."}}]}}"""
    done: dict[str, str] = {}
    unique = list(dict.fromkeys(sentences))
    for start in range(0, len(unique), BATCH):
        todo = unique[start:start + BATCH]
        for _ in range(max_attempts):
            user = "\n".join(f"[{n}] {s}" for n, s in enumerate(todo, start=1))
            try:
                raw = provider.generate_json(system, user, schema=TRANSLATION_SCHEMA, temperature=0.1)
                lines = {x.n: " ".join(x.text.split()) for x in _Lines.model_validate_json(strip_fence(raw)).translations}
            except LLMUnavailableError:
                raise
            except (ScriptGenerationError, ValidationError) as exc:
                log.warning("invalid translation answer: %s", type(exc).__name__)
                continue
            for n, sentence in enumerate(todo, start=1):
                if lines.get(n) and not _numbers(sentence) - _numbers(lines[n]):
                    done[sentence] = lines[n]
            todo = [s for s in todo if s not in done]
            if not todo:
                break
        for sentence in todo:
            log.warning("no reliable translation for %r", sentence)
    if unique and len(done) < 0.8 * len(unique):
        raise ScriptGenerationError(f"only {len(done)} of {len(unique)} subtitles could be translated")
    return done


def translate_cues(profile: ProfileConfig, sentences: list[Cue], provider: LLMProvider) -> list[Cue]:
    lines = translate(profile, [c.text for c in sentences], provider)
    cues = [Cue(c.start, c.end, lines[c.text]) for c in sentences if c.text in lines]
    return [piece for c in without_overlaps(cues) for piece in split_long_cue(c, MAX_CHARS)]
