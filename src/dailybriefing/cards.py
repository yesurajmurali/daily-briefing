"""Text cards (vocabulary, questions, useful phrases) drawn with Pillow.

Cards only show text that is already in the checked script. The top bar and
the caption area at the bottom stay empty for the overlays added in render.py.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import LevelConfig, ProfileConfig
from .models import VocabItem

WIDTH, HEIGHT = 1920, 1080
TOP, BOTTOM = 130, 800  # usable area between the headline bar and the captions
LEFT, RIGHT = 150, 1770

BACKGROUND_TOP, BACKGROUND_BOTTOM = (30, 41, 59), (15, 23, 42)
PANEL = (51, 65, 85)
TEXT, MUTED, HIGHLIGHT = (248, 250, 252), (203, 213, 225), (251, 191, 36)

# Bold companions of the regular fonts render.py may pick.
_BOLD_NAMES = {
    "NotoSans-Regular.ttf": "NotoSans-Bold.ttf",
    "DejaVuSans.ttf": "DejaVuSans-Bold.ttf",
    "segoeui.ttf": "segoeuib.ttf",
    "arial.ttf": "arialbd.ttf",
    "Arial.ttf": "Arial Bold.ttf",
}


def bold_font(regular: Path) -> Path:
    bold = regular.with_name(_BOLD_NAMES.get(regular.name, regular.name))
    return bold if bold.is_file() else regular


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


class CardMaker:
    def __init__(self, profile: ProfileConfig, level: LevelConfig, font_file: Path, out_dir: Path):
        self._headings = profile.framing.headings
        self._accent = tuple(int(level.badge_color[i:i + 2], 16) for i in (2, 4, 6))
        self._regular, self._bold, self._out = font_file, bold_font(font_file), out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    # -- drawing helpers ------------------------------------------------------

    def _canvas(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        gradient = Image.new("RGB", (1, HEIGHT))
        for y in range(HEIGHT):
            share = y / (HEIGHT - 1)
            gradient.putpixel((0, y), tuple(
                round(a + (b - a) * share) for a, b in zip(BACKGROUND_TOP, BACKGROUND_BOTTOM)))
        image = gradient.resize((WIDTH, HEIGHT))
        return image, ImageDraw.Draw(image)

    def _fit(self, text: str, path: Path, size: int, width: int, height: int) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
        """Largest font (up to ``size``) whose wrapped text fits the box: font, lines, line height."""
        while True:
            font = ImageFont.truetype(str(path), size)
            lines, line_h = _wrap(text, font, width), round(size * 1.3)
            fits = len(lines) * line_h <= height and all(font.getlength(line) <= width for line in lines)
            if fits or size <= 24:
                return font, lines, line_h
            size -= 4

    def _text(self, draw: ImageDraw.ImageDraw, text: str, box: tuple[int, int, int, int], *, size: int,
              color: tuple, bold: bool = False, middle: bool = False) -> int:
        """Draw wrapped text into (x, y, width, height); return the y below it."""
        x, y, width, height = box
        font, lines, line_h = self._fit(text, self._bold if bold else self._regular, size, width, height)
        if middle:
            y += (height - len(lines) * line_h) // 2
        for line in lines:
            draw.text((x, y), line, font=font, fill=color)
            y += line_h
        return y

    def _heading(self, draw: ImageDraw.ImageDraw, label: str, counter: str = "") -> int:
        self._text(draw, label.rstrip(" :"), (LEFT, TOP, 1200, 60), size=42, color=MUTED, bold=True)
        if counter:
            font = ImageFont.truetype(str(self._bold), 42)
            draw.text((RIGHT, TOP), counter, font=font, fill=MUTED, anchor="ra")
        draw.rounded_rectangle((LEFT, TOP + 68, LEFT + 160, TOP + 76), radius=4, fill=self._accent)
        return TOP + 110

    def _save(self, image: Image.Image, name: str) -> Path:
        path = self._out / f"{name}.png"
        image.save(path)
        return path

    # -- cards ----------------------------------------------------------------

    def vocab(self, item: VocabItem, index: int, total: int) -> Path:
        image, draw = self._canvas()
        y = self._heading(draw, self._headings.vocabulary, f"{index + 1} / {total}")
        y = self._text(draw, item.term, (LEFT, y + 10, RIGHT - LEFT, 260), size=120, color=TEXT, bold=True)
        self._text(draw, item.gloss, (LEFT, y + 10, RIGHT - LEFT, 90), size=60, color=HIGHLIGHT)
        top = 560
        draw.rounded_rectangle((LEFT, top, RIGHT, BOTTOM), radius=24, fill=PANEL)
        draw.rounded_rectangle((LEFT, top, LEFT + 14, BOTTOM), radius=7, fill=self._accent)
        self._text(draw, item.example, (LEFT + 60, top + 20, RIGHT - LEFT - 110, BOTTOM - top - 40),
                   size=58, color=TEXT, middle=True)
        return self._save(image, f"vocab_{index:02d}")

    def vocab_list(self, items: list[VocabItem]) -> Path:
        image, draw = self._canvas()
        y = self._heading(draw, self._headings.vocabulary)
        row = min((BOTTOM - y) // max(len(items), 1), 120)
        for item in items:
            draw.rounded_rectangle((LEFT, y, RIGHT, y + row - 14), radius=16, fill=PANEL)
            self._text(draw, item.term, (LEFT + 40, y, 820, row - 14), size=54, color=TEXT, bold=True, middle=True)
            self._text(draw, item.gloss, (LEFT + 900, y, 680, row - 14), size=46, color=HIGHLIGHT, middle=True)
            y += row
        return self._save(image, "vocab_list")

    def headline(self, text: str, index: int, total: int) -> Path:
        image, draw = self._canvas()
        y = self._heading(draw, self._headings.news, f"{index + 1} / {total}")
        draw.rounded_rectangle((LEFT, y + 60, LEFT + 18, BOTTOM - 100), radius=9, fill=self._accent)
        self._text(draw, text, (LEFT + 70, y + 60, RIGHT - LEFT - 70, BOTTOM - y - 160), size=104, color=TEXT, bold=True,
                   middle=True)
        return self._save(image, f"headline_{index:02d}")

    def headline_list(self, headlines: list[str]) -> Path:
        if len(headlines) <= 6:
            return self._numbered(self._headings.news, headlines, "headline_list")
        image, draw = self._canvas()
        y0 = self._heading(draw, self._headings.news)
        rows, gap = -(-len(headlines) // 2), 30
        row, width = min((BOTTOM - y0) // rows, 130), (RIGHT - LEFT - gap) // 2
        number = ImageFont.truetype(str(self._bold), 44)
        for i, text in enumerate(headlines):
            x, y = LEFT + (i // rows) * (width + gap), y0 + (i % rows) * row
            draw.rounded_rectangle((x, y, x + width, y + row - 14), radius=16, fill=PANEL)
            draw.text((x + 50, y + (row - 14) // 2), str(i + 1), font=number, fill=HIGHLIGHT, anchor="mm")
            self._text(draw, text, (x + 100, y, width - 125, row - 14), size=40, color=TEXT, middle=True)
        return self._save(image, "headline_list")

    def question(self, text: str, index: int, total: int) -> Path:
        image, draw = self._canvas()
        y = self._heading(draw, self._headings.questions, f"{index + 1} / {total}")
        radius, cy = 90, (y + BOTTOM) // 2
        draw.ellipse((LEFT, cy - radius, LEFT + 2 * radius, cy + radius), fill=self._accent)
        font = ImageFont.truetype(str(self._bold), 100)
        draw.text((LEFT + radius, cy), str(index + 1), font=font, fill=TEXT, anchor="mm")
        self._text(draw, text, (LEFT + 260, y, RIGHT - LEFT - 260, BOTTOM - y), size=78, color=TEXT, bold=True, middle=True)
        return self._save(image, f"question_{index:02d}")

    def _numbered(self, label: str, texts: list[str], name: str) -> Path:
        image, draw = self._canvas()
        y = self._heading(draw, label)
        row = min((BOTTOM - y) // max(len(texts), 1), 200)
        for i, text in enumerate(texts, start=1):
            draw.rounded_rectangle((LEFT, y, RIGHT, y + row - 18), radius=18, fill=PANEL)
            font = ImageFont.truetype(str(self._bold), min(60, row // 2))
            draw.text((LEFT + 60, y + (row - 18) // 2), str(i), font=font, fill=HIGHLIGHT, anchor="mm")
            self._text(draw, text, (LEFT + 120, y, RIGHT - LEFT - 160, row - 18), size=50, color=TEXT, middle=True)
            y += row
        return self._save(image, name)

    def question_list(self, questions: list[str]) -> Path:
        return self._numbered(self._headings.questions, questions, "question_list")

    def phrases(self, phrases: list[str]) -> Path:
        return self._numbered(self._headings.redemittel, phrases, "phrases")
