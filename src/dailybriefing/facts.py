"""Locale-aware extraction of numbers and dates.

All locale knowledge (separators, month names, date patterns) comes from the
profile's ``LanguageConfig``; this module holds no language data itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import LanguageConfig


@dataclass(frozen=True)
class DateMention:
    raw: str
    day: int
    month: int
    year: int | None

    @property
    def iso(self) -> str:
        if self.year is None:
            return f"--{self.month:02d}-{self.day:02d}"
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"


@dataclass(frozen=True)
class NumberMention:
    raw: str
    value: float


@dataclass(frozen=True)
class Extraction:
    dates: list[DateMention]
    numbers: list[NumberMention]


def parse_iso_date(value: str) -> tuple[int | None, int, int]:
    """Parse ``YYYY-MM-DD`` or ``--MM-DD`` into (year, month, day)."""
    if value.startswith("--"):
        month, day = value[2:].split("-")
        return None, int(month), int(day)
    year, month, day = value.split("-")[:3]
    return int(year), int(month), int(day[:2])


def format_date(language: LanguageConfig, value: str) -> str:
    """Write an ISO fact date the way the target language does."""
    year, month, day = parse_iso_date(value)
    name = language.month_names[month - 1][0]
    if year is None:
        return language.date_format_no_year.format(day=day, month=name)
    return language.date_format.format(day=day, month=name, year=year)


class FactExtractor:
    def __init__(self, language: LanguageConfig):
        self._language = language
        self._month_lookup: dict[str, int] = {}
        for index, variants in enumerate(language.month_names, start=1):
            for variant in variants:
                self._month_lookup[variant.casefold()] = index
                self._month_lookup[variant.casefold().rstrip(".")] = index

        alternation = "|".join(
            re.escape(v) for v in sorted({v for vs in language.month_names for v in vs}, key=len, reverse=True)
        )

        def with_months(pattern: str | None) -> re.Pattern[str] | None:
            return re.compile(pattern.replace("{months}", f"(?:{alternation})"), re.IGNORECASE) if pattern else None

        self._textual = with_months(language.textual_date_pattern)
        self._elliptical = with_months(language.elliptical_date_pattern)
        self._numeric = re.compile(language.numeric_date_pattern) if language.numeric_date_pattern else None

        dec = re.escape(language.number_format.decimal_separator)
        tho = re.escape(language.number_format.thousands_separator)
        self._dec = language.number_format.decimal_separator
        self._tho = language.number_format.thousands_separator
        self._number = re.compile(
            rf"(?<!\w)(?<!\d{dec})(?<!\d{tho})"
            rf"(?:\d{{1,3}}(?:{tho}\d{{3}})+(?:{dec}\d+)?|\d+(?:{dec}\d+)?)"
            rf"(?!\w)(?!{dec}\d)(?!{tho}\d{{3}})"
        )

    def _month(self, token: str) -> int | None:
        token = token.strip()
        if token.isdigit():
            return int(token)
        return self._month_lookup.get(token.casefold()) or self._month_lookup.get(token.casefold().rstrip("."))

    def _dates(self, text: str) -> tuple[list[DateMention], list[tuple[int, int]]]:
        mentions: list[DateMention] = []
        spans: list[tuple[int, int]] = []
        for pattern in (self._numeric, self._textual, self._elliptical):
            if pattern is None:
                continue
            for m in pattern.finditer(text):
                if any(s <= m.start() < e for s, e in spans):
                    continue
                groups = m.groupdict()
                month = self._month(groups["month"])
                day = int(groups["day"])
                year = int(groups["year"]) if groups.get("year") else None
                if month is None or not (1 <= month <= 12 and 1 <= day <= 31):
                    continue
                mentions.append(DateMention(raw=m.group(0), day=day, month=month, year=year))
                spans.append(m.span())
        return mentions, spans

    def parse_number(self, raw: str) -> float:
        return float(raw.replace(self._tho, "").replace(self._dec, "."))

    def extract(self, text: str) -> Extraction:
        dates, spans = self._dates(text)
        masked = list(text)
        for start, end in spans:
            masked[start:end] = " " * (end - start)
        numbers = [
            NumberMention(raw=m.group(0), value=self.parse_number(m.group(0)))
            for m in self._number.finditer("".join(masked))
        ]
        return Extraction(dates=dates, numbers=numbers)


_CACHE: dict[str, FactExtractor] = {}


def extractor_for(language: LanguageConfig) -> FactExtractor:
    key = language.model_dump_json()
    if key not in _CACHE:
        _CACHE[key] = FactExtractor(language)
    return _CACHE[key]
