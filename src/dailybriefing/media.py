"""Thin FFmpeg/ffprobe wrappers shared by TTS, images and rendering."""

from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


class MediaError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe: $FFMPEG_DIR, PATH, then winget's install folder."""
    exe = f"{name}.exe" if os.name == "nt" else name
    if os.getenv("FFMPEG_DIR"):
        candidate = Path(os.environ["FFMPEG_DIR"]) / exe
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        local = os.getenv("LOCALAPPDATA", "")
        patterns = [
            f"{local}/Microsoft/WinGet/Links/{exe}",
            f"{local}/Microsoft/WinGet/Packages/Gyan.FFmpeg*/**/bin/{exe}",
        ]
        for pattern in patterns:
            hits = sorted(glob.glob(pattern, recursive=True))
            if hits:
                return hits[-1]
    raise MediaError(f"{name} not found: install FFmpeg or set FFMPEG_DIR")


def ffmpeg_available() -> bool:
    try:
        find_binary("ffmpeg")
        find_binary("ffprobe")
        return True
    except MediaError:
        return False


def run_ffmpeg(args: list[str], *, cwd: Path | None = None, timeout: float = 1800) -> None:
    cmd = [find_binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *args]
    log.debug("ffmpeg %s", " ".join(args))
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [find_binary("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    try:
        return float(json.loads(proc.stdout)["format"]["duration"])
    except (KeyError, ValueError) as exc:
        raise MediaError(f"ffprobe returned no duration for {path}") from exc
