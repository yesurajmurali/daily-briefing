"""FFmpeg 1080p30 renderer.

Two passes, so the expensive part is shared across levels:
1. ``render_base`` — Ken Burns ``zoompan`` clip per panel, concatenated, once
   per story, long enough for the longest level.
2. ``render_episode`` — per level: trim the base, draw the level badge,
   headline bar, AI/learning disclosure (first N seconds), burn captions,
   mux the narration.

All filter inputs (font, text, captions) are copied into the work dir and
referenced by relative path: this sidesteps FFmpeg's filter escaping of
Windows drive letters and arbitrary headline punctuation.
"""

from __future__ import annotations

import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import LevelConfig, ProfileConfig
from .media import MediaError, probe_duration, run_ffmpeg

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 1920, 1080, 30
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-r", str(FPS)]

# (path, family) candidates; first existing wins. Override with DAILYBRIEFING_FONT_FILE.
FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "Noto Sans"),
    ("/usr/share/fonts/noto/NotoSans-Regular.ttf", "Noto Sans"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVu Sans"),
    ("C:/Windows/Fonts/NotoSans-Regular.ttf", "Noto Sans"),
    ("C:/Windows/Fonts/segoeui.ttf", "Segoe UI"),
    ("C:/Windows/Fonts/arial.ttf", "Arial"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "Arial"),
]


class RenderError(RuntimeError):
    pass


def resolve_font(profile: ProfileConfig) -> tuple[Path, str]:
    """Return (font file, family). Prefers the profile's family when present."""
    override = os.getenv("DAILYBRIEFING_FONT_FILE")
    if override:
        if not Path(override).is_file():
            raise RenderError(f"DAILYBRIEFING_FONT_FILE does not exist: {override}")
        return Path(override), os.getenv("DAILYBRIEFING_FONT_FAMILY", profile.render.font_family)
    existing = [(Path(p), fam) for p, fam in FONT_CANDIDATES if Path(p).is_file()]
    for path, fam in existing:
        if fam == profile.render.font_family:
            return path, fam
    if existing:
        path, fam = existing[0]
        log.warning("font %r not found; using %s (%s)", profile.render.font_family, fam, path)
        return path, fam
    raise RenderError("no usable font found: install fonts-noto-core or set DAILYBRIEFING_FONT_FILE")


# --------------------------------------------------------------------------- #
# Pass 1: shared Ken Burns base
# --------------------------------------------------------------------------- #


def _kenburns_filter(index: int, frames: int) -> str:
    # Alternate zoom-in / zoom-out and drift direction for variety.
    zoom_in = index % 2 == 0
    z = "min(1.0+0.15*on/{f},1.15)" if zoom_in else "max(1.15-0.15*on/{f},1.0)"
    x = ["iw/2-(iw/zoom/2)", "(iw-iw/zoom)*on/{f}", "(iw-iw/zoom)*(1-on/{f})"][index % 3]
    return (
        f"scale=4000:-2,zoompan=z='{z.format(f=frames)}':x='{x.format(f=frames)}':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1"
    )


def render_base(panels: list[Path], duration_s: float, out_path: Path) -> Path:
    """Render the panel slideshow once; cached by file existence and length."""
    if out_path.is_file():
        try:
            if probe_duration(out_path) >= duration_s - 0.05:
                log.info("reusing base video %s", out_path)
                return out_path
        except MediaError:
            pass
    if not panels:
        raise RenderError("no panels to render")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / "clips"
    work.mkdir(exist_ok=True)
    per_panel = duration_s / len(panels)
    frames = max(int(round(per_panel * FPS)), 1)
    clips = [work / f"clip_{i:02d}.mp4" for i in range(len(panels))]

    def render_clip(i: int) -> None:
        log.info("Ken Burns panel %d/%d (%.1fs)", i + 1, len(panels), per_panel)
        run_ffmpeg(["-i", str(panels[i]), "-vf", _kenburns_filter(i, frames), "-frames:v", str(frames),
                    *X264, "-threads", "2", "-an", str(clips[i])])

    # zoompan is single-threaded, so render panels concurrently.
    workers = int(os.getenv("RENDER_WORKERS", "0")) or max(1, min(len(panels), (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(render_clip, range(len(panels))))
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", listing.name, "-c", "copy", str(out_path.resolve())], cwd=work)
    return out_path


# --------------------------------------------------------------------------- #
# Pass 2: per-level overlays, captions and audio
# --------------------------------------------------------------------------- #


def _hex(color: str) -> str:
    return "0x" + color.removeprefix("0x").removeprefix("#")


def build_overlay_filter(profile: ProfileConfig, level: LevelConfig, font_family: str, *, captions: bool = True) -> str:
    """Filter chain using files in the work dir: font.ttf, headline.txt, level.txt, badge.txt, captions.srt."""
    bar_h, pad = 96, 28
    badge_w = 150
    parts = [
        # headline bar + level badge
        f"drawbox=x=0:y=0:w=iw:h={bar_h}:color=black@0.62:t=fill",
        f"drawbox=x=0:y=0:w={badge_w}:h={bar_h}:color={_hex(level.badge_color)}@1:t=fill",
        f"drawtext=fontfile=font.ttf:expansion=none:textfile=level.txt:fontsize=48:fontcolor=white"
        f":x=({badge_w}-text_w)/2:y=({bar_h}-text_h)/2",
        f"drawtext=fontfile=font.ttf:expansion=none:textfile=headline.txt:fontsize=40:fontcolor=white"
        f":x={badge_w + pad}:y=({bar_h}-text_h)/2",
    ]
    if profile.compliance.require_ai_disclosure and profile.render.disclosure_seconds > 0:
        secs = profile.render.disclosure_seconds
        parts.append(
            f"drawtext=fontfile=font.ttf:expansion=none:textfile=badge.txt:fontsize=34:fontcolor=white"
            f":box=1:boxcolor=black@0.7:boxborderw=18:x=(w-text_w)/2:y={bar_h + 40}"
            f":enable='lt(t\\,{secs:g})'"
        )
    if captions:
        style = (f"FontName={font_family},FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 f"BorderStyle=1,Outline=2,Shadow=0,MarginV=36,Alignment=2")
        parts.append(f"subtitles=captions.srt:fontsdir=.:charenc=UTF-8:force_style='{style}'")
    return ",".join(parts)


def _fit_headline(text: str, max_chars: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def render_episode(
    profile: ProfileConfig,
    level_id: str,
    *,
    base_video: Path,
    audio: Path,
    captions: Path,
    headline: str,
    duration_s: float,
    out_path: Path,
) -> Path:
    level = profile.level(level_id)
    work = out_path.parent / f"render_{level.id}"
    work.mkdir(parents=True, exist_ok=True)
    font_file, family = resolve_font(profile)
    shutil.copyfile(font_file, work / "font.ttf")
    shutil.copyfile(captions, work / "captions.srt")
    (work / "headline.txt").write_text(_fit_headline(headline), encoding="utf-8")
    (work / "level.txt").write_text(level.id, encoding="utf-8")
    (work / "badge.txt").write_text(profile.framing.badge_text, encoding="utf-8")

    vf = build_overlay_filter(profile, level, family)
    out_abs = out_path.resolve()
    run_ffmpeg([
        "-i", str(base_video.resolve()), "-i", str(audio.resolve()),
        "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration_s:.3f}",
        "-vf", vf, *X264, "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_abs),
    ], cwd=work)
    return out_path
