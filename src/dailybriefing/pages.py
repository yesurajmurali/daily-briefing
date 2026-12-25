"""Daily Markdown study sheets for GitHub Pages (``gh-pages`` branch).

Layout on the Pages site:
    <profile_id>/index.md                 list of sheets (rebuilt by CI)
    <profile_id>/sheets/<date>_<level>.md one sheet per episode

    python -m dailybriefing.pages index --profile de_b2_c1 --site-dir <gh-pages checkout>
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import date
from pathlib import Path

from .config import ProfileConfig, load_profile
from .models import BriefingScript
from .tts import ChapterMark, format_timestamp

_SHEET_NAME = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<level>[^.]+)\.md$")


def _heading(label: str) -> str:
    return label.rstrip().rstrip(":").rstrip()


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _yaml_str(text: str) -> str:
    return '"' + " ".join(text.split()).replace("\\", "\\\\").replace('"', '\\"') + '"'


def sheet_filename(run_date: date, level_id: str) -> str:
    return f"{run_date.isoformat()}_{level_id}.md"


def site_base_url(profile: ProfileConfig) -> str | None:
    base = os.getenv(profile.framing.cta_url_env)
    return base.rstrip("/") if base else None


def sheet_url(profile: ProfileConfig, run_date: date, level_id: str) -> str | None:
    """Public URL of a sheet; ``$<cta_url_env>`` is the Pages site root."""
    base = site_base_url(profile)
    if not base:
        return None
    return f"{base}/{profile.profile_id}/sheets/{run_date.isoformat()}_{level_id}.html"


def render_sheet(
    profile: ProfileConfig,
    script: BriefingScript,
    run_date: date,
    *,
    chapters: list[ChapterMark] | None = None,
    video_url: str | None = None,
) -> str:
    h = profile.framing.headings
    level = profile.level(script.level_id)
    lines = [
        "---",
        f"title: {_yaml_str(f'{script.title} ({level.id})')}",
        f"date: {run_date.isoformat()}",
        f"level: {_yaml_str(level.id)}",
        f"lang: {profile.language.code}",
        "---",
        "",
        # LLM text must never be interpreted as Liquid by Jekyll.
        "{% raw %}",
        f"# {script.title}",
        "",
        f"> {' '.join(profile.framing.disclosure_footer.split())}",
        "",
        f"**{_heading(h.level)}:** {level.id} · {run_date.isoformat()}",
    ]
    if video_url:
        lines += ["", f"▶ {video_url}"]
    lines += ["", f"## {_heading(h.summary)}", "", *script.summary.strip().splitlines()]

    if script.vocabulary:
        lines += ["", f"## {_heading(h.vocabulary)}", "", "| | | |", "|---|---|---|"]
    lines += [f"| **{_cell(v.term)}** | {_cell(v.gloss)} | {_cell(v.example)} |" for v in script.vocabulary]

    if script.redemittel:
        lines += ["", f"## {_heading(h.redemittel)}", ""]
        lines += [f"- {' '.join(r.split())}" for r in script.redemittel]

    if script.comprehension_questions:
        lines += ["", f"## {_heading(h.questions)}", ""]
    lines += [f"{i}. {' '.join(q.split())}" for i, q in enumerate(script.comprehension_questions, start=1)]

    if chapters:
        lines += ["", f"## {_heading(h.chapters)}", ""]
        lines += [f"- `{c.timestamp}` {c.label}" for c in chapters]

    lines += ["", f"## {_heading(h.transcript)}"]
    for section in script.sections:
        lines += ["", f"### {section.label}", "", section.text.strip()]

    lines += ["", f"## {_heading(h.sources)}", ""]
    for src in script.sources:
        publisher = f" — {src.publisher}" if src.publisher else ""
        lines.append(f"- [{_cell(src.title)}]({src.url}){publisher}")
    lines += ["{% endraw %}", ""]
    return "\n".join(lines)


def write_sheet(
    profile: ProfileConfig,
    script: BriefingScript,
    run_date: date,
    *,
    root: Path = Path("output/pages"),
    chapters: list[ChapterMark] | None = None,
    video_url: str | None = None,
) -> Path:
    out = root / profile.profile_id / sheet_filename(run_date, script.level_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_sheet(profile, script, run_date, chapters=chapters, video_url=video_url), encoding="utf-8")
    return out


def _sheet_title(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines()[1:8]:
        if line.startswith("title:"):
            return line.split(":", 1)[1].strip().strip('"').replace('\\"', '"')
    return path.stem


def build_index(profile: ProfileConfig, sheets_dir: Path) -> str:
    """Markdown index of all sheets, newest first, grouped by date."""
    entries = []
    for path in sheets_dir.glob("*.md"):
        m = _SHEET_NAME.match(path.name)
        if m:
            entries.append((m["date"], m["level"], path))
    entries.sort(key=lambda e: (e[0], e[1]), reverse=True)
    lines = ["---", f"title: {_yaml_str(profile.framing.headings.index_title)}", "---", "",
             f"# {profile.framing.headings.index_title}", "",
             f"> {' '.join(profile.framing.disclosure_footer.split())}", ""]
    current = None
    for day, level, path in entries:
        if day != current:
            lines += ["", f"## {day}", ""]
            current = day
        lines.append(f"- **{level}** — [{_sheet_title(path)}](sheets/{path.stem}.html)")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dailybriefing.pages")
    p.add_argument("command", choices=["index"])
    p.add_argument("--profile", required=True)
    p.add_argument("--site-dir", type=Path, required=True, help="gh-pages checkout")
    args = p.parse_args(argv)
    profile = load_profile(args.profile)
    sheets = args.site_dir / profile.profile_id / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    index = args.site_dir / profile.profile_id / "index.md"
    index.write_text(build_index(profile, sheets), encoding="utf-8")
    print(f"wrote {index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
