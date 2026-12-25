"""Scripts for daily news overviews.

Every story is written on its own from its own articles, then one request adds
the language part (words, questions). Greeting, word explanations and questions
are put together with the templates in the profile, so the text cannot drift
from the cards on screen and is never padded to reach a length. After a failed
check only the affected parts are rewritten; a story that keeps failing is dropped.
"""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, ValidationError

from .config import LevelConfig, ProfileConfig
from .digest import expand_profile
from .facts import extractor_for, format_date
from .factcheck import split_sentences
from .models import BriefingScript, FactSheet, ScriptSection, VocabItem, count_words
from .qa import QAReport, copied_passages, longest_verbatim_run, overlap_ratio
from .scripts import (
    LLMProvider,
    LLMUnavailableError,
    ScriptGenerationError,
    fix_spelling,
    strict_object,
    strip_fence,
)

log = logging.getLogger(__name__)

_STR = {"type": "string"}
STORY_SCHEMA = strict_object(story_text=_STR)
LANGUAGE_SCHEMA = strict_object(
    title=_STR,
    words={"type": "array", "items": strict_object(term=_STR, gloss=_STR, explanation=_STR, example=_STR)},
    grammar_note=_STR,
    redemittel={"type": "array", "items": _STR},
    questions={"type": "array", "items": strict_object(question=_STR, answer=_STR)},
)
_STORY_HEAD = re.compile(r"^=== STORY \d+: .* ===\n", re.MULTILINE)


class _StoryText(BaseModel):
    story_text: str


class _Word(BaseModel):
    term: str
    gloss: str
    explanation: str
    example: str


class _Question(BaseModel):
    question: str
    answer: str  # words from the news texts; only used to check the question


class LanguagePart(BaseModel):
    title: str
    words: list[_Word]
    grammar_note: str
    redemittel: list[str]
    questions: list[_Question]


def story_sources(fs: FactSheet) -> list[str]:
    return [part.strip() for part in _STORY_HEAD.split(fs.source_text)[1:]]


def drop_stories(fs: FactSheet, numbers: set[int]) -> FactSheet:
    """``fs`` without the stories with these (1-based) numbers."""
    kept = [(s, t) for n, (s, t) in enumerate(zip(fs.stories, story_sources(fs)), start=1) if n not in numbers]
    return fs.model_copy(update={
        "stories": [s for s, _ in kept],
        "source_text": "\n\n".join(f"=== STORY {i}: {s.headline} ===\n{t}" for i, (s, t) in enumerate(kept, start=1)),
    })


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?", "…")) else f"{text}."


def _key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


class OverviewWriter:
    def __init__(self, profile: ProfileConfig, level_id: str, fs: FactSheet, provider: LLMProvider):
        self._base = profile
        self.fs, self._provider = fs, provider
        self.level: LevelConfig = profile.level(level_id)
        self._digest = profile.episode.digest
        self._texts: list[str] = []
        self._language: LanguagePart | None = None

    @property
    def profile(self) -> ProfileConfig:
        return expand_profile(self._base, self.fs)

    # -- requests ---------------------------------------------------------------

    def _ask(self, system: str, user: str, schema: dict, model: type[BaseModel], attempts: int = 3):
        error: Exception | None = None
        for _ in range(attempts):
            try:
                return model.model_validate_json(
                    strip_fence(self._provider.generate_json(system, user, schema=schema, temperature=0.4)))
            except LLMUnavailableError:
                raise
            except (ScriptGenerationError, ValidationError) as exc:
                error = exc
        raise ScriptGenerationError(f"no valid answer after {attempts} attempts") from error

    def _write_story(self, index: int, notes: list[str] | None = None, previous: str = "") -> str:
        lang, words = self._base.language, self._digest.story_words
        source = story_sources(self.fs)[index]
        extraction = extractor_for(lang).extract(source)
        published = self.fs.published_at.date().isoformat() if self.fs.published_at else None
        dates = [format_date(lang, d) for d in dict.fromkeys([*(d.iso for d in extraction.dates), *([published] if published else [])])]
        max_copy = self._base.compliance.max_verbatim_words
        system = f"""You write one short item of a neutral news overview, spoken in {lang.name} ({lang.locale}), for learners at CEFR level {self.level.id}.
{lang.spelling_note or ""}
Length: {max(3, round(words / 16))} to {max(3, round(words / 16)) + 1} complete sentences, about {words} words. Level style: {self.level.style_instructions}

Content:
- Say what happened: what, where, when, who was involved, and one or two facts that help to understand it.
- The listeners do NOT hear the headline. The first sentence must be clear on its own and name the place, country, person or
  event it is about. Always use the names from the source; never hide them behind vague words such as "a city", "the country
  concerned", "the incident" or "a traditional event". Every sentence must tell the listeners something concrete.
- Keep official levels, ranks and grades exactly (e.g. the second-highest warning level), in line with the headline.
- Use ONLY facts from the source. Keep its certainty ("probably" stays "probably"). Say exactly what is finished and what is not.
  With every number, date and name, state exactly what the source connects it with. If you are unsure, leave it out.
- Leave out opinions, demands, accusations, threats, praise, solidarity and reactions of any person, party or government,
  even if the source reports them. No quotes, no speculation about motives, blame or the future.
- Sober words: no judging, emotional or dramatic adjectives. If a figure or fact comes from one authority, name it briefly.
- Your own words: never more than {max_copy // 2} consecutive words as in the source. Change the sentence structure and
  the verbs for that; names, places, numbers and technical terms stay as they are.
- Numbers above twelve in digits, and all numbers and dates exactly as in the lists below, or leave them out.
- Do not mention the publisher or when something was reported or broadcast. If the source has little, write less.
- Spoken prose only, no word lists, glosses or English words. Do not repeat the headline word for word, do not greet, do not address the listeners, no closing remark.

Return ONLY a JSON object: {{"story_text": "..."}}"""
        user = f"""HEADLINE (shown on screen, not spoken): {self.fs.stories[index].headline}
NUMBERS allowed: {json.dumps([n.raw for n in extraction.numbers], ensure_ascii=False)}
DATES allowed: {json.dumps(dates, ensure_ascii=False)}

SOURCE
\"\"\"
{source}
\"\"\"
"""
        notes = list(notes or [])
        text = previous
        for _ in range(3):
            request = user
            if text:
                request += f"\nYOUR LAST VERSION\n{text}\n\nCorrect these problems and return the whole item again:\n" + "\n".join(f"- {n}" for n in notes)
            text = fix_spelling(self._base, " ".join(self._ask(system, request, STORY_SCHEMA, _StoryText).story_text.split()))
            notes = self._quick_check(text, source, dates)
            if not notes:
                break
        return text

    def _quick_check(self, text: str, source: str, dates: list[str]) -> list[str]:
        notes, extractor = [], extractor_for(self._base.language)
        words, wanted = count_words(text), self._digest.story_words
        if not wanted * 0.6 <= words <= wanted * 1.5:
            notes.append(f"The item has {words} words; it should have about {wanted}.")
        allowed = {n.value for n in extractor.extract(source).numbers}
        small = self._base.qa.small_integer_allowlist_max
        bad = [n.raw for n in extractor.extract(text).numbers if n.value not in allowed and not (n.value.is_integer() and 0 <= n.value <= small)]
        if bad:
            notes.append(f"These numbers are not in the source: {bad}")
        run, passage = longest_verbatim_run(text, source)
        if run > self._base.compliance.max_verbatim_words:
            notes.append(f'Rephrase this copied passage with different words and sentence structure: "{passage}"')
        return notes

    def _write_language(self, notes: list[str] | None = None) -> LanguagePart:
        if not {s.visual for s in self._base.episode.sections} & {"vocabulary", "questions"}:  # news only
            return LanguagePart(title=self.fs.title, words=[], grammar_note="", redemittel=[], questions=[])
        lang, n_words, n_q = self._base.language, self.level.min_vocab_items, self._base.episode.comprehension_questions
        system = f"""You add the language exercises to a {lang.name} news overview for learners at CEFR level {self.level.id}.
{lang.spelling_note or ""}
Use only what the news texts say; add no facts. All texts in {lang.name}, only "gloss" in English.

- "words": exactly {n_words} words that occur in the news texts, from different stories, in the order of the stories. Choose words
  that learners will meet again in many news items, not rare technical terms.
  "term": dictionary form, nouns with article. "gloss": English translation. "explanation": ONE full sentence that begins
  with the term exactly as in "term" and explains it in simple {lang.name}. "example": one short, sensible sentence of 6 to 12 words that CONTAINS the word
  in the same meaning, as a native speaker would really say it. It must not claim anything about today's news and has no
  numbers, dates or names.
- "grammar_note": two or three sentences that explain one structure that occurs in the news texts, with a correct example.
- "redemittel": exactly {self.level.min_redemittel} useful phrases for talking about news (empty list if 0).
- "questions": exactly {n_q} questions, each about a different story, with one clear answer. "answer": the 1 to 6
  words that answer it, copied exactly from the news texts. Ask only for something that is said there literally.
- "title": neutral title naming two or three topics, at most 60 characters, no judgement, no question.

Return ONLY a JSON object: {{"title": "...", "words": [{{"term": "...", "gloss": "...", "explanation": "...", "example": "..."}}],
"grammar_note": "...", "redemittel": [], "questions": [{{"question": "...", "answer": "..."}}]}}"""
        user = "NEWS TEXTS\n" + "\n\n".join(f"{s.headline}\n{t}" for s, t in zip(self.fs.stories, self._texts))
        for _ in range(3):
            request = user + ("\n\nAvoid these problems of your last version:\n" + "\n".join(f"- {n}" for n in notes) if notes else "")
            part = self._ask(system, request, LANGUAGE_SCHEMA, LanguagePart)
            problems = self._language_problems(part)
            if not problems:
                return part.model_copy(update={"words": part.words[:n_words], "questions": part.questions[:n_q],
                                               "redemittel": part.redemittel[: self.level.min_redemittel]})
            log.info("[%s] exercises: %s", self.level.id, "; ".join(problems))
            notes = [*(notes or []), *problems]
        raise ScriptGenerationError("incomplete language part")

    def _language_problems(self, part: LanguagePart) -> list[str]:
        n_words, n_q, n_phrases = self.level.min_vocab_items, self._base.episode.comprehension_questions, self.level.min_redemittel
        problems = []
        if len(part.words) < n_words or len(part.questions) < n_q or len(part.redemittel) < n_phrases:
            problems.append(f"Return exactly {n_words} words, {n_phrases} redemittel and {n_q} questions.")
        for w in part.words[:n_words]:
            stem = max(re.findall(r"\w+", w.term.casefold()) or [""], key=len)
            stem = stem[: max(4, len(stem) * 2 // 3)]  # tolerate inflection
            for name, text in (("example", w.example), ("explanation", w.explanation)):
                if not stem or stem not in text.casefold():
                    problems.append(f'The {name} for "{w.term}" does not contain the word: "{text}"')
        news = f" {_key(' '.join(self._texts))} "
        for q in part.questions[:n_q]:
            if not _key(q.answer) or f" {_key(q.answer)} " not in news:
                problems.append(f'The answer to "{q.question}" is not in the news texts literally: "{q.answer}"')
        return problems

    # -- assembly ---------------------------------------------------------------

    def _assemble(self) -> BriefingScript:
        spoken, part = self._digest.spoken, self._language
        date = format_date(self._base.language, self.fs.published_at.date().isoformat())
        headlines = [_sentence(s.headline) for s in self.fs.stories]

        def fix(text: str) -> str:
            return fix_spelling(self._base, " ".join(text.split()))

        words = [VocabItem(term=fix(w.term), gloss=w.gloss.strip(), example=fix(_sentence(w.example))) for w in part.words]
        questions = [fix(q.question) for q in part.questions]
        phrases = [fix(r) for r in part.redemittel]
        vocabulary = [spoken.vocabulary_intro] + [
            spoken.word.format(term=v.term, explanation=fix(_sentence(w.explanation)), example=v.example)
            for v, w in zip(words, part.words)
        ] + ([fix(_sentence(part.grammar_note))] if part.grammar_note else [])
        if phrases:
            vocabulary += [spoken.phrases_intro, *map(_sentence, phrases)]
        texts = {
            "headlines": " ".join([spoken.intro.format(date=date), *headlines[: self._digest.intro_headlines],
                                   *filter(None, [spoken.transition])]),
            "vocabulary": " ".join(vocabulary),
            "questions": " ".join([spoken.questions_intro, *questions, spoken.outro.format(date=date)]),
            "closing": spoken.outro.format(date=date),
        }
        stories = iter(self._texts)
        return BriefingScript(
            profile_id=self._base.profile_id, level_id=self.level.id, language_code=self._base.language.code,
            story_hash=self.fs.story_hash, title=fix(part.title), summary=fix(" ".join(headlines)),
            sections=[ScriptSection(id=s.id, label=s.label, text=next(stories) if s.visual == "story" else texts[s.visual])
                      for s in self.profile.episode.sections],
            vocabulary=words, redemittel=phrases, comprehension_questions=questions,
            sources=self.fs.sources, llm_provider=getattr(self._provider, "name", ""),
        )

    def fixed_sentences(self) -> set[str]:
        """Template sentences and headlines (checked when they were chosen): no need to check them again."""
        spoken = self._digest.spoken
        date = format_date(self._base.language, self.fs.published_at.date().isoformat())
        texts = [spoken.intro.format(date=date), spoken.transition, spoken.vocabulary_intro, spoken.phrases_intro, spoken.questions_intro,
                 spoken.outro.format(date=date), *(_sentence(s.headline) for s in self.fs.stories)]
        return {sentence for t in texts for sentence in split_sentences(t)}

    def write(self) -> BriefingScript:
        log.info("[%s] writing %d stories", self.level.id, len(self.fs.stories))
        self._texts = [self._write_story(i) for i in range(len(self.fs.stories))]
        self._language = self._write_language()
        return self._assemble()

    def _replace_sentence(self, sentence: str, better: str) -> bool:
        """Put ``better`` in place of ``sentence`` (or delete it). The new sentence goes through all checks again."""
        for i, text in enumerate(self._texts):
            sentences = split_sentences(text)
            if sentence not in sentences or (not better.strip() and len(sentences) < 3):
                continue
            new = fix_spelling(self._base, _sentence(better)) if better.strip() else ""
            self._texts[i] = " ".join(s for s in (new if s == sentence else s for s in sentences) if s)
            log.info("[%s] story %d: %r -> %r", self.level.id, i + 1, sentence, new)
            return True
        return False

    def _most_copied(self) -> dict[int, list[str]]:
        """The third of the stories that shares the most wording with its articles, with notes on what to change."""
        size = self._base.qa.overlap_ngram_size
        ratios = {n: overlap_ratio(t, s, size) for n, (t, s) in enumerate(zip(self._texts, story_sources(self.fs)), start=1)}
        worst = sorted((n for n in ratios if ratios[n]), key=lambda n: -ratios[n])[: -(-len(ratios) // 3)]
        return {n: ["Say these passages in a different way, but keep all names and facts: " + "; ".join(
            f'"{p}"' for p in copied_passages(self._texts[n - 1], story_sources(self.fs)[n - 1], size)[:5])] for n in worst}

    def revise(self, script: BriefingScript, report: QAReport, *, drop: bool = False, last: bool = False) -> BriefingScript:
        """Rewrite the parts of ``script`` that ``report`` complains about; with ``drop``, remove such stories.

        Loaded words and copied phrases are easy to repair, so they cost a story its place only in the ``last`` round.
        """
        story_ids = [s.id for s in self.profile.episode.sections if s.visual == "story"]
        self._texts = [script.section(i).text for i in story_ids]  # includes proofreading corrections
        stories: dict[int, list[str]] = {}
        language: list[str] = []
        copied: dict[int, list[str]] = {}
        for issue in report.issues:
            detail = issue.detail
            if issue.code == "not_neutral" and not last and self._replace_sentence(detail["quote"], detail["neutral_version"]):
                continue
            if issue.code == "source_overlap":
                copied = self._most_copied()
                continue
            quotes = [q for q in (detail.get("quote"), *detail.get("excerpts", []), *detail.get("values", [])) if q]
            if issue.code == "word_count":
                continue  # the length follows from the parts
            for quote in quotes or [""]:
                hits = [n for n, (t, s) in enumerate(zip(self._texts, self.fs.stories), start=1)
                        if quote and any(f" {_key(quote)} " in f" {_key(x)} " for x in (t, s.headline))]
                note = issue.message if detail.get("quote") or not quote else f'{issue.message}: "{quote}"'
                for n in hits:
                    stories.setdefault(n, []).append(note)
                if not hits:
                    language.append(note)
        if last:
            stories, copied = {n: stories.get(n, []) + copied.get(n, []) for n in {*stories, *copied}}, {}
        if drop and stories and len(self._texts) - len(stories) >= self._digest.min_stories:
            log.warning("[%s] dropping stories that still fail: %s", self.level.id,
                        [self.fs.stories[n - 1].headline for n in stories])
            self._texts = [t for n, t in enumerate(self._texts, start=1) if n not in stories]
            self.fs = drop_stories(self.fs, set(stories))
        else:
            for n, notes in {n: stories.get(n, []) + copied.get(n, []) for n in sorted({*stories, *copied})}.items():
                log.info("[%s] rewriting story %d (%d notes)", self.level.id, n, len(notes))
                self._texts[n - 1] = self._write_story(n - 1, notes, self._texts[n - 1])
        # The exercises are based on the stories, so they are written after them.
        self._language = self._write_language(language)
        return self._assemble()
