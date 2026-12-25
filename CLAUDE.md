# DailyBriefing — Multi-Language Learning Pipeline

## Stack
- Python 3.12+, `pyproject.toml`, Pydantic v2, `httpx`, `feedparser`, `trafilatura`, `psycopg[binary]`
- State & Audit DB: Supabase PostgreSQL (`runs`, `audit_log`); in-memory under `--dry-run`
- LLM: provider-agnostic (`gemini` default, `groq`, `openai`, `mock`) via `LLM_PROVIDER`
- TTS: `edge-tts>=7.4.0` (free default, chunked per section) with per-profile/level overrides (`edge`, `elevenlabs`, `mock`)
- Visuals: Shared daily cartoon PNGs per `(profile_id, story_hash)` (`IMAGE_PROVIDER`, Cloudflare Workers AI free tier) + vocabulary/question cards timed to the narration + FFmpeg 1080p Ken Burns + burned-in Unicode `.srt`
- Study Sheets: Daily Markdown sheets pushed to `gh-pages`
- Upload: YouTube Data API v3 (`google-api-python-client`, `google-auth`)

## Layout
- `src/dailybriefing/config.py` profile models · `models.py` FactSheet/BriefingScript · `facts.py` locale-aware number/date extraction
- `legal.py` Impressum builder: details from git-ignored `impressum.yaml` (CI: `IMPRESSUM_YAML` secret), wording from `legal/templates/impressum_<JURISDICTION>.md`
- `net.py` IPv4-first name resolution (hosts with broken IPv6)
- `digest.py` daily overview: choose, screen and merge several stories (`episode.digest` in the profile; one section per story via `expand_profile`) · `overview.py` its scripts (one request per story, fixed spoken templates, rewrites only failing parts, drops stories) · `neutrality.py` LLM check for opinions/one-sided wording
- `ingest.py` RSS + full-article fact extraction · `scripts.py` LLM script generation · `qa.py` grounding/overlap/quarantine · `proofread.py` LLM language corrections + question check · `factcheck.py` LLM check of script vs. article · `db.py`
- `tts.py` per-section TTS + SRT + chapters · `storyboard.py` LLM scene plan (once per story) + per-level slide timing · `cards.py` headline/vocabulary/question cards (Pillow) · `translate.py` second, smaller subtitle line (`render.translation`) · `images.py` shared panels (`cloudflare`, `replicate`, `openai`, `mock`) · `render.py` slide clips + overlays per level · `media.py` FFmpeg wrappers
- `pages.py` study sheets + gh-pages index · `uploader.py` privacy/Impressum gates, description, YouTube upload · `run.py` CLI (resumable per day)
- `scripts/yt_auth.py` one-time OAuth refresh token · `.github/workflows/daily-learning-brief.yml` daily matrix + gh-pages publish

## Commands
- Setup: `python -m venv .venv && .venv/Scripts/pip install -e .[dev]`
- Tests: `pytest -q`
- Dry run (no keys needed): `TTS_PROVIDER=mock python -m dailybriefing.run --profile de_b2_c1 --levels B2 C1 --dry-run --llm mock`
- Stop early: `--until qa|tts|render|upload`; re-running the same day resumes stored scripts instead of picking a new story
- Go public after review: `--human-approved --privacy public`
- Impressum: `python -m dailybriefing.legal check --profile de_b2_c1` / `build --profile de_b2_c1`

## Non-Negotiable Rules
- Zero hardcoded language codes, CEFR levels, voices, month names, number formats, or legal rules in Python; load from `profiles/<profile_id>.yaml`.
- Never download, transcribe, or re-upload third-party video/audio. Article text is used transiently for fact extraction and QA only — never persisted (`FactSheet.source_text` is excluded from serialization).
- Every number, date, and currency MUST ground in `FactSheet`.
- Enforce per-profile `compliance` rules (fail-closed on missing required Impressum, downgrade `public` to `private` unless `--human-approved`, and honor `quarantine_action`).
- News overviews report only events that happened: no opinions, reactions or claims of one side; words of uncertainty ("probably") are never removed.
- Never use pictures from news feeds or articles (agency copyright).
- Tests never touch real accounts: `tests/conftest.py` blocks `.env`, credentials and the network; keep it that way.
- Never commit operator personal data (`impressum.yaml`); only the example with placeholders.
- Always preserve `framing.disclosure_footer` and sources during description truncation.
