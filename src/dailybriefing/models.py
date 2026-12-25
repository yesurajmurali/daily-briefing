"""Language-neutral data models shared across pipeline stages."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field

_WORD = re.compile(r"\w+", re.UNICODE)


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


class SourceRef(BaseModel):
    title: str
    url: str
    publisher: str | None = None


class Story(BaseModel):
    """One story of a news overview."""

    headline: str
    category: str
    sources: list[SourceRef]


class FactSheet(BaseModel):
    """Facts extracted from one news story, or from all stories of a news overview.

    ``source_text`` (the article body) is kept in memory only, for script
    generation and overlap QA. It is excluded from serialization so it is
    never persisted to the database or written to disk.
    """

    profile_id: str
    language_code: str
    story_hash: str
    title: str
    summary: str = ""
    url: str
    source_name: str = ""
    published_at: datetime | None = None
    fetched_at: datetime
    full_article: bool = False
    numbers: list[str] = Field(default_factory=list)  # raw mentions, e.g. "1.200", "3,5"
    number_values: list[float] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)  # "YYYY-MM-DD" or "--MM-DD"
    stories: list[Story] = Field(default_factory=list)  # news overview only
    source_text: str = Field(default="", exclude=True, repr=False)

    @property
    def sources(self) -> list[SourceRef]:
        if self.stories:
            return [s for story in self.stories for s in story.sources]
        return [SourceRef(title=self.title, url=self.url, publisher=self.source_name or None)]


class ScriptSection(BaseModel):
    id: str
    label: str
    text: str

    @property
    def word_count(self) -> int:
        return count_words(self.text)


class VocabItem(BaseModel):
    term: str
    gloss: str
    example: str


class BriefingScript(BaseModel):
    profile_id: str
    level_id: str
    language_code: str
    story_hash: str
    title: str
    summary: str
    sections: list[ScriptSection]
    vocabulary: list[VocabItem]
    redemittel: list[str] = Field(default_factory=list)
    comprehension_questions: list[str]
    sources: list[SourceRef]
    llm_provider: str = ""
    attempts: int = 1

    @property
    def word_count(self) -> int:
        """Spoken words: section narration only."""
        return sum(s.word_count for s in self.sections)

    def section(self, section_id: str) -> ScriptSection | None:
        return next((s for s in self.sections if s.id == section_id), None)

    def all_text(self) -> str:
        """Every learner-facing string, for grounding, overlap and risk checks."""
        parts = [self.title, self.summary, *(s.text for s in self.sections)]
        for v in self.vocabulary:
            parts += [v.term, v.gloss, v.example]
        parts += self.redemittel
        parts += self.comprehension_questions
        return "\n".join(parts)
