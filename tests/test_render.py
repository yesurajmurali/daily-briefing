from __future__ import annotations

import base64
import json
import subprocess

import httpx
import pytest
from conftest import make_factsheet

from dailybriefing.cards import CardMaker
from dailybriefing.images import (
    SAFETY_SUFFIX,
    CloudflareProvider,
    ImageError,
    MockImageProvider,
    ReplicateProvider,
    build_panel_prompts,
    generate_panels,
    get_image_provider,
)
from dailybriefing.media import ffmpeg_available, find_binary, probe_duration
from dailybriefing.render import RenderError, build_overlay_filter, render_episode, render_slides, resolve_font
from dailybriefing.storyboard import Scene, Slide
from dailybriefing.tts import Cue, format_srt

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="FFmpeg not installed")


def _small(profile, panels=2):
    return profile.model_copy(update={"episode": profile.episode.model_copy(update={"shared_panels": panels})})


def _scenes(n):
    return [Scene(section_id="hook", description=f"Scene number {i}.") for i in range(n)]


def test_panel_prompts(de_profile):
    prompts = build_panel_prompts(de_profile, _scenes(3))
    assert all(p.startswith(de_profile.episode.image_style_prompt) and p.endswith(SAFETY_SUFFIX) for p in prompts)
    assert "Scene number 2. " in prompts[2]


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
    first = generate_panels(profile, fs, _scenes(3), root=tmp_path, provider=provider)
    second = generate_panels(profile, fs, _scenes(3), root=tmp_path, provider=provider)  # e.g. the C1 level
    assert first == second and provider.calls == 3
    assert first[0].parent == tmp_path / "panels" / profile.profile_id / fs.story_hash
    first[1].unlink()
    generate_panels(profile, fs, _scenes(3), root=tmp_path, provider=provider)
    assert provider.calls == 4  # only the missing panel
    provider.name = "other"  # pictures of another provider (e.g. mock gradients) are not reused
    generate_panels(profile, fs, _scenes(3), root=tmp_path, provider=provider)
    assert provider.calls == 7


def test_panels_reject_foreign_factsheet(de_profile, fr_profile, tmp_path):
    with pytest.raises(ImageError):
        generate_panels(de_profile, make_factsheet(fr_profile), _scenes(1), root=tmp_path, provider=CountingProvider())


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


def _cloudflare(responses, seen):
    def handler(request):
        seen.append(request)
        return responses.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return CloudflareProvider("acc", "tok", "@cf/m", client=client, sleep=lambda s: None)


def test_cloudflare_provider_retries_when_busy(tmp_path):
    seen = []
    ok = httpx.Response(200, json={"result": {"image": base64.b64encode(b"IMG").decode()}})
    _cloudflare([httpx.Response(429, text="busy"), ok], seen).generate("a prompt", tmp_path / "p.png", 0)
    assert (tmp_path / "p.png").read_bytes() == b"IMG" and len(seen) == 2
    assert str(seen[0].url).endswith("/accounts/acc/ai/run/@cf/m")
    assert b"a prompt" in seen[0].content and b"1344" in seen[0].content


def test_cloudflare_provider_reports_errors_without_token(tmp_path):
    seen = []
    with pytest.raises(ImageError, match="HTTP 401") as exc:
        _cloudflare([httpx.Response(401, text="bad login")], seen).generate("p", tmp_path / "p.png", 0)
    assert len(seen) == 1 and "tok" not in str(exc.value)


def test_image_provider_env(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    with pytest.raises(ImageError, match="CLOUDFLARE_API_TOKEN"):
        get_image_provider("cloudflare")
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


def test_top_bar_changes_with_the_story(de_profile):
    vf = build_overlay_filter(de_profile, de_profile.level("B2"), "X", headline_starts=[0.0, 26.5])
    assert "headline_0.txt" in vf and "gte(t\\,0.000)*lt(t\\,26.500)" in vf
    assert "headline_1.txt" in vf and "enable='gte(t\\,26.500)'" in vf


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
    picture = generate_panels(profile, fs, _scenes(1), root=tmp_path, provider=MockImageProvider())[0]
    font, _ = resolve_font(profile)
    card = CardMaker(profile, profile.level("B2"), font, tmp_path / "cards").question("Wer?", 0, 1)
    slides = [Slide(0.0, 1.21, picture, True), Slide(1.21, 2.5, card, False)]
    base = render_slides(slides, tmp_path / "base.mp4")
    assert probe_duration(base) == pytest.approx(3.5, abs=0.05)  # one spare second

    from dailybriefing.media import run_ffmpeg
    audio = tmp_path / "a.mp3"
    run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440", "-t", "2.5", str(audio)])
    srt = tmp_path / "c.srt"
    srt.write_text(format_srt([Cue(0.2, 2.0, "Grüße – äöüß „Test“")]), encoding="utf-8")

    out = render_episode(profile, "B2", base_video=base, audio=audio, captions=srt,
                         headlines=[(0.0, "Headline: with 'quotes', commas & 100% special chars"), (1.2, "Zweite")], duration_s=2.5,
                         out_path=tmp_path / "ep.mp4")
    assert probe_duration(out) == pytest.approx(2.5, abs=0.15)
    streams = _streams(out)
    video = next(s for s in streams if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1920, 1080)
    assert any(s["codec_type"] == "audio" for s in streams)
