"""Shared editorial cartoon panels, generated once per (profile_id, story_hash).

Providers: ``mock`` (FFmpeg gradients, offline), ``cloudflare`` (Workers AI,
free daily allowance), ``replicate``
(black-forest-labs/flux-schnell), ``openai`` (Images API). Choose with
``$IMAGE_PROVIDER``. Panels are reused by every level of the story.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import httpx

from .config import ProfileConfig
from .media import run_ffmpeg
from .models import FactSheet
from .storyboard import Scene

log = logging.getLogger(__name__)

PROVIDER_ENV = "IMAGE_PROVIDER"
DEFAULT_PROVIDER = "mock"

SAFETY_SUFFIX = (
    "No text, no letters, no captions, no logos, no flags, no signature, no watermarks. Full-bleed picture without border or frame. "
    "No recognizable real people or public figures; generic illustrated characters only. No gore."
)


class ImageError(RuntimeError):
    pass


class ImageProvider(Protocol):
    name: str

    def generate(self, prompt: str, out_path: Path, index: int) -> None: ...


def build_panel_prompts(profile: ProfileConfig, scenes: list[Scene]) -> list[str]:
    return [f"{profile.episode.image_style_prompt} {s.description.strip().rstrip('.')}. {SAFETY_SUFFIX}" for s in scenes]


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


class CloudflareProvider:
    """Workers AI (free daily allowance), FLUX.2 klein in 16:9."""

    name = "cloudflare"
    URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
    ATTEMPTS = 4

    def __init__(self, account_id: str, token: str, model: str, client: httpx.Client | None = None, *, sleep=time.sleep):
        self._url, self._token, self._sleep = self.URL.format(account=account_id, model=model), token, sleep
        self._client = client or httpx.Client(timeout=httpx.Timeout(120, connect=15))

    def generate(self, prompt: str, out_path: Path, index: int) -> None:
        fields = {"prompt": prompt, "width": "1344", "height": "768", "seed": str(1000 + index)}
        for attempt in range(1, self.ATTEMPTS + 1):
            try:
                resp = self._client.post(self._url, headers={"Authorization": f"Bearer {self._token}"},
                                         files={k: (None, v) for k, v in fields.items()})
                error = f"HTTP {resp.status_code}: {resp.text[:300]}" if resp.is_error else ""
                retry = resp.status_code == 429 or resp.status_code >= 500
            except httpx.TransportError as exc:
                error, retry = repr(exc), True
            if not error:
                out_path.write_bytes(base64.b64decode(resp.json()["result"]["image"]))
                return
            if not retry or attempt == self.ATTEMPTS:
                raise ImageError(f"Cloudflare {error}")
            self._sleep(3 * attempt)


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
    if name == "cloudflare":
        account, token = os.getenv("CLOUDFLARE_ACCOUNT_ID"), os.getenv("CLOUDFLARE_API_TOKEN")
        if not account or not token:
            raise ImageError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set (IMAGE_PROVIDER=cloudflare)")
        return CloudflareProvider(account, token,
                                  os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b"))
    raise ImageError(f"unknown image provider {name!r} (mock|cloudflare|replicate|openai)")


def panel_dir(root: Path, profile_id: str, story_hash: str) -> Path:
    return root / "panels" / profile_id / story_hash


def generate_panels(
    profile: ProfileConfig,
    fs: FactSheet,
    scenes: list[Scene],
    *,
    root: Path = Path("output"),
    provider: ImageProvider | None = None,
) -> list[Path]:
    """One PNG per scene; a picture is reused while provider and prompt stay the same."""
    if fs.profile_id != profile.profile_id:
        raise ImageError("factsheet belongs to a different profile")
    provider = provider or get_image_provider()
    out = panel_dir(root, profile.profile_id, fs.story_hash)
    out.mkdir(parents=True, exist_ok=True)
    prompts = build_panel_prompts(profile, scenes)
    paths = [out / f"panel_{i:02d}_{provider.name}_{hashlib.sha256(p.encode()).hexdigest()[:8]}.png"
             for i, p in enumerate(prompts)]
    missing = [i for i, p in enumerate(paths) if not p.is_file() or p.stat().st_size == 0]
    if missing:
        log.info("generating %d/%d panels with %s", len(missing), len(paths), provider.name)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda i: provider.generate(prompts[i], paths[i], i), missing))
    else:
        log.info("reusing %d cached panels for %s", len(paths), fs.story_hash)
    return paths
