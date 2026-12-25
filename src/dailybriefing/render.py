"""FFmpeg 1080p30 renderer.

Two passes per level:
1. ``render_slides`` — one clip per storyboard slide (Ken Burns ``zoompan`` for
   pictures, still for text cards), cut to the narration and concatenated.
2. ``render_episode`` — draw the level badge, headline bar, AI/learning
   disclosure (first N seconds), burn captions, mux the narration.

All filter inputs (font, text, captions) are copied into the work dir and
referenced by relative path: this sidesteps FFmpeg's filter escaping of
Windows drive letters and arbitrary headline punctuation.
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import LevelConfig, ProfileConfig
from .media import run_ffmpeg
from .storyboard import Slide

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
# Pass 1: slides
# --------------------------------------------------------------------------- #


def _kenburns_filter(index: int, frames: int) -> str:
    # Alternate zoom-in / zoom-out and drift direction for variety.
    zoom_in = index % 2 == 0
    z = "min(1.0+0.15*on/{f},1.15)" if zoom_in else "max(1.15-0.15*on/{f},1.0)"
    x = ["iw/2-(iw/zoom/2)", "(iw-iw/zoom)*on/{f}", "(iw-iw/zoom)*(1-on/{f})"][index % 3]
    return (
        f"scale=4000:2250:force_original_aspect_ratio=increase,crop=4000:2250,zoompan=z='{z.format(f=frames)}':x='{x.format(f=frames)}':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1"
    )


def render_slides(slides: list[Slide], out_path: Path) -> Path:
    """Render one clip per slide and join them. Cuts are rounded to frames, so they never drift from the audio."""
    if not slides:
        raise RenderError("no slides to render")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = out_path.parent / "clips"
    work.mkdir(exist_ok=True)
    clips = [work / f"clip_{i:02d}.mp4" for i in range(len(slides))]

    def render_clip(i: int) -> None:
        slide = slides[i]
        # One spare second at the end; render_episode trims to the audio length.
        end = slide.end + (1.0 if i == len(slides) - 1 else 0.0)
        frames = max(round(end * FPS) - round(slide.start * FPS), 1)
        if slide.moving:
            source, vf = ["-i", str(slide.image)], _kenburns_filter(i, frames)
        else:
            source, vf = ["-loop", "1", "-framerate", str(FPS), "-i", str(slide.image)], f"scale={WIDTH}:{HEIGHT},setsar=1"
        run_ffmpeg([*source, "-vf", vf, "-frames:v", str(frames), *X264, "-threads", "2", "-an", str(clips[i])])

    # zoompan is single-threaded, so render clips concurrently.
    workers = int(os.getenv("RENDER_WORKERS", "0")) or max(1, min(len(slides), (os.cpu_count() or 2) // 2))
    log.info("rendering %d slides (%d at a time)", len(slides), workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(render_clip, range(len(slides))))
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", listing.name, "-c", "copy", str(out_path.resolve())], cwd=work)
    return out_path


# --------------------------------------------------------------------------- #
# Pass 2: per-level overlays, captions and audio
# --------------------------------------------------------------------------- #


def _hex(color: str) -> str:
    return "0x" + color.removeprefix("0x").removeprefix("#")


def build_overlay_filter(profile: ProfileConfig, level: LevelConfig, font_family: str, *, captions: bool = True,
                         translation: bool = False, headline_starts: Sequence[float] = (0.0,)) -> str:
    """Filter chain using files in the work dir: font.ttf, headline_<i>.txt (shown from ``headline_starts[i]``), level.txt, badge.txt, captions.srt, translation.srt."""
    bar_h, pad = 96, 28
    badge_w = 150
    parts = [
        # headline bar + level badge
        f"drawbox=x=0:y=0:w=iw:h={bar_h}:color=black@0.62:t=fill",
        f"drawbox=x=0:y=0:w={badge_w}:h={bar_h}:color={_hex(level.badge_color)}@1:t=fill",
        f"drawtext=fontfile=font.ttf:expansion=none:textfile=level.txt:fontsize=48:fontcolor=white"
        f":x=({badge_w}-text_w)/2:y=({bar_h}-text_h)/2",
    ]
    for i, start in enumerate(headline_starts):
        end = headline_starts[i + 1] if i + 1 < len(headline_starts) else None
        shown = f"gte(t\\,{start:.3f})" + (f"*lt(t\\,{end:.3f})" if end is not None else "")
        parts.append(f"drawtext=fontfile=font.ttf:expansion=none:textfile=headline_{i}.txt:fontsize=40:fontcolor=white"
                     f":x={badge_w + pad}:y=({bar_h}-text_h)/2:enable='{shown}'")
    if profile.compliance.require_ai_disclosure and profile.render.disclosure_seconds > 0:
        secs = profile.render.disclosure_seconds
        parts.append(
            f"drawtext=fontfile=font.ttf:expansion=none:textfile=badge.txt:fontsize=34:fontcolor=white"
            f":box=1:boxcolor=black@0.7:boxborderw=18:x=(w-text_w)/2:y={bar_h + 40}"
            f":enable='lt(t\\,{secs:g})'"
        )
    if captions:
        def subtitles(name: str, size: int, color: str, outline: float, margin: int) -> str:
            style = (f"FontName={font_family},FontSize={size},PrimaryColour={color},OutlineColour=&H00000000,"
                     f"BorderStyle=1,Outline={outline},Shadow=0,MarginV={margin},Alignment=2")
            return f"subtitles={name}:fontsdir=.:charenc=UTF-8:force_style='{style}'"

        # With a translation, the captions move up and the smaller second line goes below them.
        parts.append(subtitles("captions.srt", 16, "&H00FFFFFF", 2, 36 if translation else 16))
        if translation:
            parts.append(subtitles("translation.srt", 11, "&H0080E0FF", 1.4, 8))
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
    headlines: list[tuple[float, str]],  # (start in seconds, text of the top bar)
    duration_s: float,
    out_path: Path,
    translation: Path | None = None,
) -> Path:
    level = profile.level(level_id)
    work = out_path.parent / f"render_{level.id}"
    work.mkdir(parents=True, exist_ok=True)
    font_file, family = resolve_font(profile)
    shutil.copyfile(font_file, work / "font.ttf")
    shutil.copyfile(captions, work / "captions.srt")
    if translation:
        shutil.copyfile(translation, work / "translation.srt")
    for i, (_, text) in enumerate(headlines):
        (work / f"headline_{i}.txt").write_text(_fit_headline(text), encoding="utf-8")
    (work / "level.txt").write_text(level.id, encoding="utf-8")
    (work / "badge.txt").write_text(profile.framing.badge_text, encoding="utf-8")

    vf = build_overlay_filter(profile, level, family, translation=translation is not None,
                              headline_starts=[start for start, _ in headlines])
    out_abs = out_path.resolve()
    run_ffmpeg([
        "-i", str(base_video.resolve()), "-i", str(audio.resolve()),
        "-map", "0:v:0", "-map", "1:a:0", "-t", f"{duration_s:.3f}",
        "-vf", vf, *X264, "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_abs),
    ], cwd=work)
    return out_path
