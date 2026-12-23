"""Shared editorial cartoon panels, generated once per (profile_id, story_hash).

Providers: ``mock`` (FFmpeg gradients, offline), ``replicate``
(black-forest-labs/flux-schnell), ``openai`` (Images API). Choose with
``$IMAGE_PROVIDER``. Panels are reused by every level of the story.
"""

from __future__ import annotations

import base64
import logging
import os
import time
from pathlib import Path
from typing import Protocol

import httpx

from .config import ProfileConfig
from .media import run_ffmpeg
from .models import FactSheet

log = logging.getLogger(__name__)

PROVIDER_ENV = "IMAGE_PROVIDER"
DEFAULT_PROVIDER = "mock"

# Language-neutral composition beats, cycled across panels.
BEATS = [
    "establishing wide shot of the setting of the story",
    "the people affected, shown as generic anonymous characters",
    "a symbolic object that represents the core issue",
    "a close-up detail that explains how it works",
    "a contrast between two viewpoints, shown visually",
    "a map-like or diagrammatic metaphor without any text",
    "everyday life impact on ordinary people",
    "decision-makers at a meeting table, anonymous figures",
    "a before-and-after visual metaphor",
    "a calm reflective scene for reviewing vocabulary",
    "a forward-looking scene hinting at what happens next",
    "a friendly closing scene with a notebook and headphones",
]
SAFETY_SUFFIX = (
    "No text, no letters, no captions, no logos, no watermarks. "
    "No recognizable real people or public figures; generic illustrated characters only. No gore."
)


class ImageError(RuntimeError):
    pass


class ImageProvider(Protocol):
    name: str

    def generate(self, prompt: str, out_path: Path, index: int) -> None: ...


def build_panel_prompts(profile: ProfileConfig, fs: FactSheet) -> list[str]:
    n = profile.episode.shared_panels
    topic = fs.title if not fs.summary else f"{fs.title}. {fs.summary[:300]}"
    return [
        f"{profile.episode.image_style_prompt} Panel {i + 1} of {n} for a story about: {topic}. "
        f"Composition: {BEATS[i % len(BEATS)]}. {SAFETY_SUFFIX}"
        for i in range(n)
    ]


class MockImageProvider:
    name = "mock"

    def generate(self, prompt: str, out_path: Path, index: int) -> None:
        hue = (index * 37) % 360
        run_ffmpeg([
            "-f", "lavfi", "-i", "gradients=s=1920x1080:n=2:speed=0:seed=" + str(index + 1),
            "-frames:v", "1", "-vf", f"hue=h={hue}", str(out_path),
        ])


class ReplicateProvider:
    name = "replicate"
    URL = "https://api.replicate.com/v1/models/{model}/predictions"

    def __init__(self, token: str, model: str = "black-forest-labs/flux-schnell", client: httpx.Client | None = None,
                 *, sleep=time.sleep):
        self._token, self._model, self._sleep = token, model, sleep
        self._client = client or httpx.Client(timeout=httpx.Timeout(120, connect=15))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Prefer": "wait"}

    def generate(self, prompt: str, out_path: Path, index: int) -> None:
        resp = self._client.post(
            self.URL.format(model=self._model),
            headers=self._headers(),
            json={"input": {"prompt": prompt, "aspect_ratio": "16:9", "output_format": "png",
                            "num_outputs": 1, "seed": 1000 + index}},
        )
        if resp.is_error:
            raise ImageError(f"Replicate HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        deadline = time.monotonic() + 180
        while data.get("status") not in ("succeeded", "failed", "canceled"):
            if time.monotonic() > deadline:
                raise ImageError("Replicate prediction timed out")
            self._sleep(2)
            data = self._client.get(data["urls"]["get"], headers=self._headers()).json()
        if data["status"] != "succeeded":
            raise ImageError(f"Replicate prediction {data['status']}: {data.get('error')}")
        output = data["output"]
        url = output[0] if isinstance(output, list) else output
        img = self._client.get(url)
        img.raise_for_status()
        out_path.write_bytes(img.content)


class OpenAIImageProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, client: httpx.Client | None = None):
        self._key, self._model = api_key, model
        self._client = client or httpx.Client(timeout=httpx.Timeout(180, connect=15))

    def generate(self, prompt: str, out_path: Path, index: int) -> None:
        resp = self._client.post(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/images/generations",
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self._model, "prompt": prompt, "size": "1536x1024", "n": 1},
        )
        if resp.is_error:
            raise ImageError(f"OpenAI images HTTP {resp.status_code}: {resp.text[:300]}")
        out_path.write_bytes(base64.b64decode(resp.json()["data"][0]["b64_json"]))


def get_image_provider(name: str | None = None) -> ImageProvider:
    name = (name or os.getenv(PROVIDER_ENV) or DEFAULT_PROVIDER).lower()
    if name == "mock":
        return MockImageProvider()
    if name == "replicate":
        token = os.getenv("REPLICATE_API_TOKEN")
        if not token:
            raise ImageError("REPLICATE_API_TOKEN is not set (IMAGE_PROVIDER=replicate)")
        return ReplicateProvider(token, os.getenv("REPLICATE_MODEL", "black-forest-labs/flux-schnell"))
    if name == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ImageError("OPENAI_API_KEY is not set (IMAGE_PROVIDER=openai)")
        return OpenAIImageProvider(key, os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"))
    raise ImageError(f"unknown image provider {name!r} (mock|replicate|openai)")


def panel_dir(root: Path, profile_id: str, story_hash: str) -> Path:
    return root / "panels" / profile_id / story_hash


def generate_panels(
    profile: ProfileConfig,
    fs: FactSheet,
    *,
    root: Path = Path("output"),
    provider: ImageProvider | None = None,
) -> list[Path]:
    """Return the story's panel PNGs, generating only the ones missing."""
    if fs.profile_id != profile.profile_id:
        raise ImageError("factsheet belongs to a different profile")
    out = panel_dir(root, profile.profile_id, fs.story_hash)
    out.mkdir(parents=True, exist_ok=True)
    prompts = build_panel_prompts(profile, fs)
    (out / "prompts.txt").write_text("\n\n".join(prompts), encoding="utf-8")
    paths = [out / f"panel_{i:02d}.png" for i in range(len(prompts))]
    missing = [i for i, p in enumerate(paths) if not p.is_file() or p.stat().st_size == 0]
    if missing:
        provider = provider or get_image_provider()
        log.info("generating %d/%d panels with %s", len(missing), len(paths), provider.name)
        for i in missing:
            provider.generate(prompts[i], paths[i], i)
    else:
        log.info("reusing %d cached panels for %s", len(paths), fs.story_hash)
    return paths
