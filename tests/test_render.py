from __future__ import annotations

import json
import subprocess

import httpx
import pytest
from conftest import make_factsheet

from dailybriefing.images import (
    SAFETY_SUFFIX,
    ImageError,
    MockImageProvider,
    ReplicateProvider,
    build_panel_prompts,
    generate_panels,
    get_image_provider,
)
from dailybriefing.media import ffmpeg_available, find_binary, probe_duration
from dailybriefing.render import RenderError, build_overlay_filter, render_base, render_episode, resolve_font
from dailybriefing.tts import Cue, format_srt

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg not installed")


def _small(profile, panels=2):
    return profile.model_copy(update={"episode": profile.episode.model_copy(update={"shared_panels": panels})})


def test_panel_prompts(de_profile):
    prompts = build_panel_prompts(de_profile, make_factsheet(de_profile))
    assert len(prompts) == de_profile.episode.shared_panels == 12
    assert all(p.startswith(de_profile.episode.image_style_prompt) and SAFETY_SUFFIX in p for p in prompts)
    assert len(set(prompts)) == 12


class CountingProvider(MockImageProvider):
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, out_path, index):
        self.calls += 1
        out_path.write_bytes(b"png")


def test_panels_shared_and_cached_per_story(de_profile, tmp_path):
    profile = _small(de_profile, 3)
    fs = make_factsheet(profile)
    provider = CountingProvider()
    first = generate_panels(profile, fs, root=tmp_path, provider=provider)
    second = generate_panels(profile, fs, root=tmp_path, provider=provider)  # e.g. the C1 level
    assert first == second and provider.calls == 3
    assert first[0].parent == tmp_path / "panels" / profile.profile_id / fs.story_hash
    first[1].unlink()
    generate_panels(profile, fs, root=tmp_path, provider=provider)
    assert provider.calls == 4  # only the missing panel


def test_panels_reject_foreign_factsheet(de_profile, fr_profile, tmp_path):
    with pytest.raises(ImageError):
        generate_panels(de_profile, make_factsheet(fr_profile), root=tmp_path, provider=CountingProvider())


def test_replicate_provider_flux_schnell(tmp_path):
    seen = {}

    def handler(request):
        if request.method == "POST":
            seen["url"] = str(request.url)
            seen["body"] = json.loads(request.content)
            seen["prefer"] = request.headers.get("prefer")
            return httpx.Response(201, json={"status": "succeeded", "output": ["https://cdn.example/img.png"]})
        return httpx.Response(200, content=b"PNGDATA")

    provider = ReplicateProvider("tok", client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider.generate("a prompt", tmp_path / "p.png", 3)
    assert seen["url"].endswith("/models/black-forest-labs/flux-schnell/predictions")
    assert seen["body"]["input"]["aspect_ratio"] == "16:9" and seen["body"]["input"]["prompt"] == "a prompt"
    assert seen["prefer"] == "wait"
    assert (tmp_path / "p.png").read_bytes() == b"PNGDATA"


def test_image_provider_env(monkeypatch):
    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    with pytest.raises(ImageError, match="REPLICATE_API_TOKEN"):
        get_image_provider("replicate")
    assert get_image_provider("mock").name == "mock"


def test_overlay_filter(de_profile):
    level = de_profile.level("C1")
    vf = build_overlay_filter(de_profile, level, "Noto Sans")
    assert "0x7C3AED" in vf  # C1 violet badge
    assert "enable='lt(t\\,8)'" in vf and "textfile=badge.txt" in vf
    assert "subtitles=captions.srt" in vf
    no_ai = de_profile.model_copy(update={"compliance": de_profile.compliance.model_copy(update={"require_ai_disclosure": False})})
    assert "badge.txt" not in build_overlay_filter(no_ai, level, "Noto Sans")


def test_font_override_must_exist(de_profile, monkeypatch, tmp_path):
    monkeypatch.setenv("DAILYBRIEFING_FONT_FILE", str(tmp_path / "missing.ttf"))
    with pytest.raises(RenderError):
        resolve_font(de_profile)


def _streams(path):
    out = subprocess.run([find_binary("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,width,height",
                          "-of", "json", str(path)], capture_output=True, text=True).stdout
    return json.loads(out)["streams"]


@needs_ffmpeg
def test_render_base_and_episode(de_profile, tmp_path):
    profile = _small(de_profile, 2)
    fs = make_factsheet(profile)
    panels = generate_panels(profile, fs, root=tmp_path, provider=MockImageProvider())
    base = render_base(panels, 3.0, tmp_path / "base.mp4")
    assert probe_duration(base) == pytest.approx(3.0, abs=0.1)
    mtime = base.stat().st_mtime
    assert render_base(panels, 2.5, tmp_path / "base.mp4").stat().st_mtime == mtime  # cached

    from dailybriefing.media import run_ffmpeg
    audio = tmp_path / "a.mp3"
    run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440", "-t", "2.5", str(audio)])
    srt = tmp_path / "c.srt"
    srt.write_text(format_srt([Cue(0.2, 2.0, "Grüße – äöüß „Test“")]), encoding="utf-8")

    out = render_episode(profile, "B2", base_video=base, audio=audio, captions=srt,
                         headline="Headline: with 'quotes', commas & 100% special chars", duration_s=2.5,
                         out_path=tmp_path / "ep.mp4")
    assert probe_duration(out) == pytest.approx(2.5, abs=0.15)
    streams = _streams(out)
    video = next(s for s in streams if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1920, 1080)
    assert any(s["codec_type"] == "audio" for s in streams)
