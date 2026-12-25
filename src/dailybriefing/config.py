"""Profile configuration.

Everything language-, level-, brand- or jurisdiction-specific lives in
``profiles/<profile_id>.yaml``. Python code only ever reads these models.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from string import Formatter
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SLUG = re.compile(r"^[a-z][a-z0-9_]*$")

PROFILES_DIR_ENV = "DAILYBRIEFING_PROFILES_DIR"


class ConfigError(ValueError):
    """Raised when a profile cannot be loaded or is invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_env_name(value: str | None) -> str | None:
    if value is not None and not _ENV_NAME.match(value):
        raise ValueError(f"not a valid environment variable name: {value!r}")
    return value


class NumberFormat(_Strict):
    decimal_separator: str = Field(".", min_length=1, max_length=1)
    thousands_separator: str = Field(",", min_length=1, max_length=1)

    @model_validator(mode="after")
    def _distinct(self) -> "NumberFormat":
        if self.decimal_separator == self.thousands_separator:
            raise ValueError("decimal and thousands separators must differ")
        return self


class SpellingFix(_Strict):
    pattern: str  # Python regex
    replace: str

    @field_validator("pattern")
    @classmethod
    def _regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex {v!r}: {exc}") from exc
        return v


class LanguageConfig(_Strict):
    code: str = Field(min_length=2, max_length=8)
    name: str
    locale: str
    timezone: str
    number_format: NumberFormat = NumberFormat()
    # 12 entries (Jan..Dec), each a list of accepted spellings/abbreviations.
    month_names: list[list[str]] = Field(min_length=12, max_length=12)
    # Regex with named groups day, month (+ optional year). ``{months}`` is
    # replaced by an alternation of all month spellings.
    textual_date_pattern: str | None = None
    # Same, for a day whose month follows only after a later day ("11. und 25.
    # April"): match the first day and put the rest in a lookahead.
    elliptical_date_pattern: str | None = None
    # Regex with named groups day, month, year (all numeric).
    numeric_date_pattern: str | None = None
    # How dates are written out for the LLM. Placeholders: {day}, {month}
    # (first spelling in month_names), {year}.
    date_format: str
    date_format_no_year: str
    # Told to the LLM (writing and proofreading), e.g. which national standard applies.
    spelling_note: str | None = None
    # Applied to every generated text, independent of the LLM.
    spelling_fixes: list[SpellingFix] = Field(default_factory=list)

    @field_validator("date_format", "date_format_no_year")
    @classmethod
    def _date_formats(cls, v: str, info: ValidationInfo) -> str:
        needed = {"day", "month"} | ({"year"} if info.field_name == "date_format" else set())
        found = {name for _, name, _, _ in Formatter().parse(v) if name is not None}
        if found != needed:
            raise ValueError(f"needs exactly the placeholders {sorted(needed)}")
        return v

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {v!r}") from exc
        return v

    @field_validator("month_names")
    @classmethod
    def _months(cls, v: list[list[str]]) -> list[list[str]]:
        if any(not variants for variants in v):
            raise ValueError("every month needs at least one spelling")
        return v

    @field_validator("textual_date_pattern", "elliptical_date_pattern")
    @classmethod
    def _textual(cls, v: str | None, info: ValidationInfo) -> str | None:
        if v is None:
            return v
        if "{months}" not in v:
            raise ValueError(f"{info.field_name} must contain the {{months}} placeholder")
        groups = re.compile(v.replace("{months}", "x")).groupindex
        if not {"day", "month"} <= set(groups):
            raise ValueError(f"{info.field_name} needs named groups 'day' and 'month'")
        return v

    @field_validator("numeric_date_pattern")
    @classmethod
    def _numeric(cls, v: str | None) -> str | None:
        if v is None:
            return v
        groups = re.compile(v).groupindex
        if not {"day", "month", "year"} <= set(groups):
            raise ValueError("numeric_date_pattern needs named groups 'day', 'month', 'year'")
        return v


class IngestionConfig(_Strict):
    rss_feeds: list[str] = Field(min_length=1)
    # Optional short publisher name per feed URL (default: the feed's own title).
    source_names: dict[str, str] = Field(default_factory=dict)
    max_stories_per_day: int = Field(1, ge=1, le=10)
    fetch_full_article: bool = True
    require_full_article: bool = True
    min_article_chars: int = Field(800, ge=0)
    max_article_chars: int = Field(20000, ge=1000)
    request_timeout_s: float = Field(20.0, gt=0)

    @field_validator("rss_feeds")
    @classmethod
    def _urls(cls, v: list[str]) -> list[str]:
        for url in v:
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"feed URL must be http(s): {url!r}")
        return v

    @model_validator(mode="after")
    def _source_names(self) -> "IngestionConfig":
        unknown = set(self.source_names) - set(self.rss_feeds)
        if unknown:
            raise ValueError(f"source_names has URLs that are not in rss_feeds: {sorted(unknown)}")
        return self


class LevelConfig(_Strict):
    id: str = Field(min_length=1)
    badge_color: str = Field(pattern=r"^0x[0-9A-Fa-f]{6}$")
    target_words_min: int = Field(ge=100)
    target_words_max: int = Field(ge=100)
    tts_provider_env: str
    tts_voice: str
    # Speaking speed of edge-tts relative to normal, e.g. "-15%"; None = EDGE_TTS_RATE or normal.
    speech_rate: str | None = Field(None, pattern=r"^[+-]\d{1,2}%$")
    elevenlabs_voice_env: str
    style_instructions: str = Field(min_length=10)
    min_vocab_items: int = Field(5, ge=0)
    min_redemittel: int = Field(0, ge=0)

    @field_validator("tts_provider_env", "elevenlabs_voice_env")
    @classmethod
    def _env_names(cls, v: str | None) -> str | None:
        return _check_env_name(v)

    @model_validator(mode="after")
    def _range(self) -> "LevelConfig":
        if self.target_words_min > self.target_words_max:
            raise ValueError(f"level {self.id}: target_words_min > target_words_max")
        return self


class SectionConfig(_Strict):
    id: str = Field(pattern=_SLUG.pattern)
    label: str = Field(min_length=1)
    # Relative share of the episode's words.
    weight: float = Field(1.0, gt=0)
    # What is on screen: drawn scenes, the list of headlines, a headline card
    # followed by scenes, vocabulary cards, question cards or the closing words.
    visual: Literal["scenes", "headlines", "story", "vocabulary", "questions", "closing"] = "scenes"
    # News overview: repeated for every story of the day.
    per_story: bool = False


def _placeholders(text: str) -> set[str]:
    return {name for _, name, _, _ in Formatter().parse(text) if name is not None}


class SpokenConfig(_Strict):
    """Fixed sentences around the news, in the target language."""

    intro: str  # placeholder {date}; the headlines follow
    transition: str = ""  # after the headlines, before the first story
    outro: str  # optional placeholder {date}
    # Only for overviews with exercises:
    vocabulary_intro: str = ""
    word: str = "{explanation} {example}"  # placeholders {explanation}, {example}, optionally {term}
    phrases_intro: str = ""
    questions_intro: str = ""

    @model_validator(mode="after")
    def _formats(self) -> "SpokenConfig":
        if _placeholders(self.intro) != {"date"} or _placeholders(self.word) - {"term"} != {"explanation", "example"}:
            raise ValueError("intro needs {date}; word needs {explanation} and {example}, optionally {term}")
        return self


class DigestConfig(_Strict):
    """Daily news overview: several short stories per episode instead of one long one."""

    title: str  # placeholder: {date}
    spoken: SpokenConfig
    story_words: int = Field(70, ge=30, le=200)
    intro_headlines: int | None = Field(None, ge=1)  # how many the greeting reads out; None = all
    stories: int = Field(5, ge=2, le=15)
    min_stories: int = Field(3, ge=1)
    max_per_category: int = Field(2, ge=1)
    max_serious: int = Field(2, ge=0)  # war, disaster, deaths
    max_age_hours: int = Field(30, ge=6, le=96)
    min_article_chars: int = Field(500, ge=100)
    max_article_chars: int = Field(3500, ge=500)
    # Days on which a story is not repeated.
    repeat_after_days: int = Field(3, ge=0, le=14)
    avoid: list[str] = Field(min_length=1)
    prefer: list[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        if _placeholders(v) != {"date"}:
            raise ValueError("needs exactly the placeholder {date}")
        return v


class EpisodeConfig(_Strict):
    # YouTube requires >= 3 chapters.
    sections: list[SectionConfig] = Field(min_length=3)
    shared_panels: int = Field(12, ge=1, le=50)
    comprehension_questions: int = Field(3, ge=0, le=10)
    image_style_prompt: str
    # Silence inserted between sections in the final audio.
    section_pause_s: float = Field(0.6, ge=0.0, le=5.0)
    digest: DigestConfig | None = None

    @field_validator("sections")
    @classmethod
    def _unique(cls, v: list[SectionConfig]) -> list[SectionConfig]:
        ids = [s.id for s in v]
        if len(ids) != len(set(ids)):
            raise ValueError("section ids must be unique")
        return v

    @model_validator(mode="after")
    def _digest(self) -> "EpisodeConfig":
        repeated = sum(s.per_story for s in self.sections)
        if repeated != (1 if self.digest else 0):
            raise ValueError("a digest needs exactly one section with per_story: true, other episodes none")
        return self


class FramingHeadings(_Strict):
    chapters: str
    vocabulary: str
    sources: str
    # Study-sheet headings (target language).
    summary: str
    transcript: str
    questions: str
    redemittel: str
    level: str
    index_title: str
    news: str
    impressum: str  # label before the legal-notice link, e.g. "Impressum:"


class FramingConfig(_Strict):
    purpose_label: str
    badge_text: str
    cta_label: str
    cta_url_env: str
    disclosure_footer: str = Field(min_length=20)
    headings: FramingHeadings

    @field_validator("cta_url_env")
    @classmethod
    def _env_names(cls, v: str | None) -> str | None:
        return _check_env_name(v)


class YouTubeConfig(_Strict):
    default_language: str
    default_privacy: Literal["private", "unlisted", "public"] = "private"
    refresh_token_env: str
    category_id: str = "27"  # Education
    # Placeholders: {title}, {level}, {channel}. Truncated to 100 chars.
    title_template: str = "{title} ({level})"
    tags: list[str] = Field(default_factory=list)

    @field_validator("refresh_token_env")
    @classmethod
    def _env_names(cls, v: str | None) -> str | None:
        return _check_env_name(v)


class ComplianceConfig(_Strict):
    jurisdictions: list[str] = Field(default_factory=list)
    require_ai_disclosure: bool = True
    require_impressum_url: bool = False
    impressum_url_env: str | None = None
    # "all": no upload at all without an Impressum URL (fail-closed).
    # "non_private": private uploads are allowed without one (testing phase);
    # unlisted/public still fail closed.
    impressum_scope: Literal["all", "non_private"] = "all"
    require_human_review_for_public: bool = True
    min_source_attribution_count: int = Field(1, ge=0)
    max_source_overlap_ratio: float = Field(0.08, ge=0.0, le=1.0)
    max_verbatim_words: int = Field(12, ge=3)
    quarantine_action: Literal["private", "skip"] = "private"
    audit_retention_days: int = Field(365, ge=1)
    quarantine_keywords: list[str] = Field(default_factory=list)

    @field_validator("impressum_url_env")
    @classmethod
    def _env_names(cls, v: str | None) -> str | None:
        return _check_env_name(v)

    @model_validator(mode="after")
    def _impressum(self) -> "ComplianceConfig":
        if self.require_impressum_url and not self.impressum_url_env:
            raise ValueError("require_impressum_url is true but impressum_url_env is not set")
        return self


class QAConfig(_Strict):
    overlap_ngram_size: int = Field(5, ge=2, le=12)
    # Bare integers 0..N (e.g. "3 Fragen") may appear without a FactSheet match.
    # Set to -1 to require grounding for every number.
    small_integer_allowlist_max: int = Field(5, ge=-1, le=20)
    # LLM pass that corrects language mistakes and finds unanswerable questions.
    proofread: bool = True
    # LLM pass comparing the script with the article sentence by sentence.
    fact_check: bool = True
    # LLM pass that finds opinions and one-sided wording (news overviews only).
    neutrality_check: bool = True
    # Script words per fact-check request: smaller is stricter but costs more requests.
    fact_check_batch_words: int = Field(500, ge=50)


class RenderConfig(_Strict):
    # Font family for captions/overlays; must cover the language's script.
    font_family: str = "Noto Sans"
    caption_max_chars: int = Field(84, ge=20, le=200)
    # Language of a second, smaller subtitle line, e.g. "English"; empty = none.
    translation: str | None = None
    disclosure_seconds: float = Field(8.0, ge=0.0, le=60.0)


class ProfileConfig(_Strict):
    profile_id: str = Field(pattern=_SLUG.pattern)
    enabled: bool = True
    title: str
    language: LanguageConfig
    ingestion: IngestionConfig
    levels: list[LevelConfig] = Field(min_length=1)
    episode: EpisodeConfig
    framing: FramingConfig
    youtube: YouTubeConfig
    compliance: ComplianceConfig
    qa: QAConfig = QAConfig()
    render: RenderConfig = RenderConfig()

    @field_validator("levels")
    @classmethod
    def _unique_levels(cls, v: list[LevelConfig]) -> list[LevelConfig]:
        ids = [lvl.id for lvl in v]
        if len(ids) != len(set(ids)):
            raise ValueError("level ids must be unique")
        return v

    @property
    def level_ids(self) -> list[str]:
        return [lvl.id for lvl in self.levels]

    def level(self, level_id: str) -> LevelConfig:
        for lvl in self.levels:
            if lvl.id == level_id:
                return lvl
        raise ConfigError(
            f"profile {self.profile_id!r} has no level {level_id!r} (available: {self.level_ids})"
        )


def profiles_dir() -> Path:
    return Path(os.getenv(PROFILES_DIR_ENV) or Path.cwd() / "profiles")


def load_profile(profile_id: str, directory: Path | None = None) -> ProfileConfig:
    directory = directory or profiles_dir()
    path = directory / f"{profile_id}.yaml"
    if not path.is_file():
        raise ConfigError(f"profile file not found: {path}")
    profile = load_profile_file(path)
    if profile.profile_id != profile_id:
        raise ConfigError(f"{path} declares profile_id {profile.profile_id!r}, expected {profile_id!r}")
    return profile


def load_profile_file(path: Path) -> ProfileConfig:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    try:
        return ProfileConfig.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"invalid profile {path}:\n{exc}") from exc


def list_profiles(directory: Path | None = None, *, enabled_only: bool = True) -> list[ProfileConfig]:
    directory = directory or profiles_dir()
    profiles = [load_profile_file(p) for p in sorted(directory.glob("*.yaml"))]
    return [p for p in profiles if p.enabled or not enabled_only]
