# DailyBriefing — Multi-Language Learning Pipeline

## Stack
- Python 3.12+, `pyproject.toml`, Pydantic v2, `httpx`, `feedparser`, `trafilatura`, `psycopg[binary]`
- State & Audit DB: Supabase PostgreSQL (`runs`, `audit_log`); in-memory under `--dry-run`
- LLM: provider-agnostic (`gemini` default, `groq`, `openai`, `mock`) via `LLM_PROVIDER`
- TTS: `edge-tts>=7.4.0` (free default, chunked per section) with per-profile/level overrides (`edge`, `elevenlabs`, `mock`)
- Visuals: Shared daily cartoon PNGs per `(profile_id, story_hash)` + FFmpeg 1080p Ken Burns + burned-in Unicode `.srt`
- Study Sheets: Daily Markdown sheets pushed to `gh-pages`
- Upload: YouTube Data API v3 (`google-api-python-client`, `google-auth`)

## Layout
- `src/dailybriefing/config.py` profile models · `models.py` FactSheet/BriefingScript · `facts.py` locale-aware number/date extraction
- `legal.py` Impressum builder: details from git-ignored `impressum.yaml` (CI: `IMPRESSUM_YAML` secret), wording from `legal/templates/impressum_<JURISDICTION>.md`
- `net.py` IPv4-first name resolution (hosts with broken IPv6)
- `ingest.py` RSS + full-article fact extraction · `scripts.py` LLM script generation · `qa.py` grounding/overlap/quarantine · `factcheck.py` LLM check of script vs. article · `db.py`
- `tts.py` per-section TTS + SRT + chapters · `images.py` shared panels · `render.py` Ken Burns base (once per story) + per-level overlays · `media.py` FFmpeg wrappers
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
- Never commit operator personal data (`impressum.yaml`); only the example with placeholders.
- Always preserve `framing.disclosure_footer` and sources during description truncation.
