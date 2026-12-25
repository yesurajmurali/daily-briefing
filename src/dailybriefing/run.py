"""Pipeline CLI: ingest -> script -> QA -> TTS -> panels -> render -> sheet -> upload.

    python -m dailybriefing.run --profile de_b2_c1 [--levels B2 C1] [--dry-run]
        [--human-approved] [--privacy private|unlisted|public]
        [--until qa|tts|render|upload] [--llm mock|gemini|groq|openai]

Idempotent per (run_date, profile_id, level, story_hash): a re-run the same day
resumes unfinished stories from their stored scripts instead of picking new
ones, and never uploads a level twice.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .cards import CardMaker
from .config import ConfigError, ProfileConfig, load_profile
from .db import RETRYABLE_STATUSES, Database, RunRecord, get_database
from .digest import build_digest, expand_profile
from .factcheck import apply_claims, check_facts
from .images import ImageError, generate_panels, panel_dir
from .ingest import IngestError, ingest
from .media import MediaError
from .models import BriefingScript, FactSheet
from .net import prefer_ipv4
from .neutrality import apply_findings, check_neutrality
from .overview import OverviewWriter
from .pages import sheet_url, write_sheet
from .proofread import apply_unanswerable, proofread
from .qa import QAReport, RiskAssessment, feedback_from_report, run_qa
from .render import RenderError, render_episode, render_slides, resolve_font
from .scripts import LLMUnavailableError, ScriptGenerationError, generate_script, get_provider
from .storyboard import build_timeline, load_or_plan_scenes
from .translate import translate_cues
from .tts import TTSError, TTSResult, format_srt, synthesize_script
from .uploader import (
    ComplianceError,
    DryRunUploader,
    UploadError,
    Uploader,
    YouTubeUploader,
    build_metadata,
    credentials_from_env,
    decide_privacy,
    resolve_impressum_url,
)

log = logging.getLogger("dailybriefing")

EXIT_OK, EXIT_ERROR, EXIT_QA_FAILED = 0, 1, 2
STAGES = ["qa", "tts", "render", "upload"]
FINAL_STATUSES = {"uploaded", "quarantined_skip", "qa_failed"}  # nothing left to do today
RESUMABLE_STATUSES = {"qa_passed", "rendered"}
OUTPUT = Path("output")
MEDIA_ERRORS = (TTSError, MediaError, RenderError, ImageError)


def _headlines(profile: ProfileConfig, title: str, tts: TTSResult) -> list[tuple[float, str]]:
    """Text of the top bar over time: the headline of the current story, otherwise the title."""
    stories = {s.id for s in profile.episode.sections if s.visual == "story"}
    return [(c.start_s if i else 0.0, c.label if c.section_id in stories else title) for i, c in enumerate(tts.chapters)
            ] or [(0.0, title)]


@dataclass
class LevelJob:
    level_id: str
    script: BriefingScript
    risk: RiskAssessment
    report: QAReport | None = None
    tts: TTSResult | None = None
    video: Path | None = None
    sheet: Path | None = None
    status: str = "qa_passed"
    fs: FactSheet | None = None  # overview: may have fewer stories than planned


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="dailybriefing.run", description=__doc__.splitlines()[0])
    p.add_argument("--profile", required=True)
    p.add_argument("--levels", nargs="+", help="level ids (default: all levels in the profile)")
    p.add_argument("--dry-run", action="store_true", help="in-memory DB, no YouTube calls; writes output/dry-run/")
    p.add_argument("--human-approved", action="store_true", help="allow unlisted/public after human review")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"], help="override youtube.default_privacy")
    p.add_argument("--until", choices=STAGES, default="upload", help="stop after this stage (default: upload)")
    p.add_argument("--llm", help="override LLM_PROVIDER")
    p.add_argument("--qa-retries", type=int, default=3, help="revisions after a failed QA (default 3)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def _local_date(profile: ProfileConfig) -> date:
    return datetime.now(ZoneInfo(profile.language.timezone)).date()


class Pipeline:
    def __init__(self, profile: ProfileConfig, db: Database, run_date: date, args: argparse.Namespace):
        self.profile, self.db, self.run_date, self.args = profile, db, run_date, args
        self.base_profile = profile  # self.profile is adapted to the stories of an overview
        self.levels: list[str] = args.levels or profile.level_ids
        self.exit_code = EXIT_OK
        self._uploader: Uploader | None = None

    # -- bookkeeping ----------------------------------------------------------

    def audit(self, fs: FactSheet, level: str | None, event: str, status: str, details: dict) -> None:
        self.db.write_audit_entry(profile_id=self.profile.profile_id, run_date=self.run_date, level=level,
                                  story_hash=fs.story_hash, event=event, status=status, details=details)

    def save(self, fs: FactSheet, job: LevelJob, stage: str, *, privacy: str | None = None,
             video_id: str | None = None, extra: dict | None = None) -> None:
        details = {"factsheet": fs.model_dump(mode="json"), "script": job.script.model_dump(mode="json"),
                   "risk": job.risk.model_dump()}
        if job.report:
            details["qa"] = job.report.model_dump(mode="json")
        if job.tts:
            details["chapters"] = [c.model_dump() for c in job.tts.chapters]
            details["duration_s"] = job.tts.duration_s
        details.update(extra or {})
        self.db.upsert_run(RunRecord(run_date=self.run_date, profile_id=self.profile.profile_id, level=job.level_id,
                                     story_hash=fs.story_hash, status=job.status, stage=stage,
                                     privacy_status=privacy, video_id=video_id, details=details))

    def fail(self, fs: FactSheet, level_id: str, stage: str, exc: Exception, script: BriefingScript | None = None) -> None:
        log.error("[%s] %s failed: %s", level_id, stage, exc)
        details = {"error": str(exc), "factsheet": fs.model_dump(mode="json")}
        if script:
            details["script"] = script.model_dump(mode="json")
        self.db.upsert_run(RunRecord(run_date=self.run_date, profile_id=self.profile.profile_id, level=level_id,
                                     story_hash=fs.story_hash, status="error", stage=stage, details=details))
        self.audit(fs, level_id, f"{stage}_error", "fail", {"error": str(exc)})
        self.exit_code = EXIT_ERROR

    # -- preflight ------------------------------------------------------------

    def preflight(self) -> None:
        """Fail fast on missing upload prerequisites before spending LLM/TTS time."""
        if self.args.dry_run or self.args.until != "upload":
            return
        credentials_from_env(self.profile)
        comp = self.profile.compliance
        if comp.require_impressum_url and comp.impressum_scope == "all":
            resolve_impressum_url(self.profile, "private", dry_run=False)

    # -- story selection -----------------------------------------------------

    def stories(self) -> list[tuple[FactSheet, dict[str, LevelJob]]]:
        """Resume today's unfinished stories; ingest new ones only if today's quota is unused."""
        today = self.db.list_runs(self.profile.profile_id, self.run_date)
        resumed: dict[str, tuple[FactSheet, dict[str, LevelJob]]] = {}
        for run in today:
            if run.status in RESUMABLE_STATUSES and run.level in self.levels:
                fs = FactSheet.model_validate(run.details["factsheet"])
                job = LevelJob(level_id=run.level, script=BriefingScript.model_validate(run.details["script"]),
                               risk=RiskAssessment.model_validate(run.details.get("risk") or {"risk_level": "low"}),
                               status=run.status)
                resumed.setdefault(fs.story_hash, (fs, {}))[1][run.level] = job
        if resumed:
            log.info("resuming %d unfinished stor%s from today", len(resumed), "y" if len(resumed) == 1 else "ies")
            return list(resumed.values())

        handled = {r.story_hash for r in today if r.status not in RETRYABLE_STATUSES}
        if len(handled) >= self.profile.ingestion.max_stories_per_day:
            log.info("today's quota of %d stor%s is already handled", self.profile.ingestion.max_stories_per_day,
                     "y" if self.profile.ingestion.max_stories_per_day == 1 else "ies")
            return []
        if self.profile.episode.digest:
            return [(self.overview(), {})]
        factsheets = ingest(self.profile, db=self.db)
        return [(fs, {}) for fs in factsheets[: self.profile.ingestion.max_stories_per_day - len(handled)]]

    def overview(self) -> FactSheet:
        """Today's news overview, without the stories of the last days."""
        covered = {}
        for days in range(1, self.profile.episode.digest.repeat_after_days + 1):
            for run in self.db.list_runs(self.profile.profile_id, self.run_date - timedelta(days=days)):
                if run.status not in RETRYABLE_STATUSES and run.details.get("factsheet"):
                    for story in FactSheet.model_validate(run.details["factsheet"]).stories:
                        covered[story.headline] = story
        editor = get_provider(self.args.llm, profile=self.profile, level=self.profile.level(self.levels[0]))
        return build_digest(self.profile, editor, covered=list(covered.values()))

    # -- stage: script + QA --------------------------------------------------

    def script_and_qa(self, fs: FactSheet, level_id: str, *, may_drop: bool = True) -> LevelJob | None:
        existing = self.db.get_run(self.run_date, self.profile.profile_id, level_id, fs.story_hash)
        if existing and existing.status in FINAL_STATUSES:
            log.info("[%s] %s already %s — skipping", level_id, fs.story_hash, existing.status)
            return None
        level = self.profile.level(level_id)
        provider = get_provider(self.args.llm, profile=self.profile, level=level, factsheet=fs)
        script = report = None
        feedback: list[str] | None = None
        writer = OverviewWriter(self.base_profile, level_id, fs, provider) if fs.stories else None
        facts_ok: set[str] = writer.fixed_sentences() if writer else set()
        neutral_ok = set(facts_ok)
        # Overviews get more rounds: each one only rewrites the parts that failed.
        rounds = self.args.qa_retries + (3 if writer else 1)
        for attempt in range(rounds):
            if writer:
                script = writer.revise(script, report, drop=attempt >= self.args.qa_retries and may_drop,
                                       last=attempt == rounds - 1) if script else writer.write()
                fs, self.profile = writer.fs, writer.profile
            else:
                script = generate_script(self.profile, level_id, fs, provider=provider, feedback=feedback,
                                         previous=script)
            report = run_qa(self.profile, fs, script)
            if report.passed and self.profile.qa.proofread:
                script, result = proofread(self.profile, script, provider)
                self.audit(fs, level_id, "proofread", "info", result.model_dump(mode="json"))
                report = apply_unanswerable(run_qa(self.profile, fs, script), result)
            if (report.passed or writer) and self.profile.qa.fact_check:
                report = apply_claims(report, check_facts(self.profile, fs, script, provider,
                                                          verified=facts_ok if writer else None))
            if writer and self.profile.qa.neutrality_check:
                report = apply_findings(report, check_neutrality(self.profile, script, provider,
                                                                  verified=neutral_ok))
            self.audit(fs, level_id, "qa_report", "pass" if report.passed else "fail", report.model_dump(mode="json"))
            if report.passed:
                break
            feedback = feedback_from_report(report)
        log.info(report.summary())
        if report.risk.risk_level == "high":
            self.audit(fs, level_id, "risk_assessment", "quarantined", report.risk.model_dump())

        job = LevelJob(level_id=level_id, script=script, risk=report.risk, report=report, fs=fs)
        if not report.passed:
            job.status = "qa_failed"
            self.exit_code = max(self.exit_code, EXIT_QA_FAILED)
        elif report.risk.quarantine_action == "skip":
            job.status = "quarantined_skip"
        self.save(fs, job, "qa", privacy="private" if report.risk.quarantine_action == "private" else None)
        if self.args.dry_run:
            self._write_dry_run(fs, job)
        return job if job.status == "qa_passed" else None

    def _write_dry_run(self, fs: FactSheet, job: LevelJob) -> None:
        out = OUTPUT / "dry-run" / self.profile.profile_id / self.run_date.isoformat()
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{job.level_id}_{fs.story_hash}.json"
        path.write_text(json.dumps({"factsheet": fs.model_dump(mode="json"), "script": job.script.model_dump(mode="json"),
                                    "qa": job.report.model_dump(mode="json") if job.report else None},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("[%s] wrote %s", job.level_id, path)

    # -- stage: TTS, panels, render, sheet ------------------------------------

    def work_dir(self, fs: FactSheet) -> Path:
        return OUTPUT / "work" / self.profile.profile_id / self.run_date.isoformat() / fs.story_hash

    def media(self, fs: FactSheet, jobs: list[LevelJob]) -> list[LevelJob]:
        done: list[LevelJob] = []
        for job in jobs:
            try:
                job.tts = synthesize_script(self.profile, job.script, self.work_dir(fs) / job.level_id)
                log.info("[%s] audio %.0fs, chapters %s", job.level_id, job.tts.duration_s,
                         " ".join(c.timestamp for c in job.tts.chapters))
                done.append(job)
            except MEDIA_ERRORS as exc:
                self.fail(fs, job.level_id, "tts", exc, job.script)
        for job in done:
            job.sheet = write_sheet(self.profile, job.script, self.run_date, root=OUTPUT / "pages",
                                    chapters=job.tts.chapters)
        if self.args.until == "tts" or not done:
            for job in done:
                self.save(fs, job, "tts")
            return done

        try:
            font, _ = resolve_font(self.profile)
            first = done[0]
            planner = get_provider(self.args.llm, profile=self.profile, level=self.profile.level(first.level_id), factsheet=fs)
            scenes = load_or_plan_scenes(self.profile, first.script, planner,
                                         panel_dir(OUTPUT, self.profile.profile_id, fs.story_hash) / "scenes.json")
            pictures = list(zip(scenes, generate_panels(self.profile, fs, scenes, root=OUTPUT)))
        except (*MEDIA_ERRORS, ScriptGenerationError) as exc:
            for job in done:
                self.fail(fs, job.level_id, "render", exc, job.script)
            return []

        rendered: list[LevelJob] = []
        videos = OUTPUT / "videos" / self.profile.profile_id / self.run_date.isoformat()
        videos.mkdir(parents=True, exist_ok=True)
        for job in done:
            try:
                work = self.work_dir(fs) / job.level_id
                cards = CardMaker(self.profile, self.profile.level(job.level_id), font, work / "cards")
                slides = build_timeline(self.profile, job.script, job.tts, pictures, cards)
                translation = None
                if self.profile.render.translation:
                    translation = work / "translation.srt"
                    translation.write_text(format_srt(translate_cues(self.profile, job.tts.sentences, planner)), encoding="utf-8")
                base = render_slides(slides, work / "base.mp4")
                job.video = render_episode(
                    self.profile, job.level_id, base_video=base, audio=job.tts.audio_path,
                    captions=job.tts.srt_path, headlines=_headlines(self.profile, fs.title, job.tts), duration_s=job.tts.duration_s,
                    translation=translation,
                    out_path=videos / f"{fs.story_hash}_{job.level_id}.mp4",
                )
                job.status = "rendered"
                self.save(fs, job, "render", extra={"video_path": str(job.video)})
                log.info("[%s] rendered %s", job.level_id, job.video)
                rendered.append(job)
            except (*MEDIA_ERRORS, ScriptGenerationError) as exc:
                self.fail(fs, job.level_id, "render", exc, job.script)
        return rendered

    # -- stage: upload --------------------------------------------------------

    def uploader(self) -> Uploader:
        if self._uploader is None:
            self._uploader = (DryRunUploader(OUTPUT / "dry-run" / self.profile.profile_id / self.run_date.isoformat())
                              if self.args.dry_run else YouTubeUploader(credentials_from_env(self.profile)))
        return self._uploader

    def upload(self, fs: FactSheet, job: LevelJob) -> None:
        try:
            decision = decide_privacy(self.profile, risk=job.risk, human_approved=self.args.human_approved,
                                      requested=self.args.privacy)
            impressum = resolve_impressum_url(self.profile, decision.privacy, dry_run=self.args.dry_run)
        except ComplianceError as exc:
            self.audit(fs, job.level_id, "compliance_block", "fail", {"error": str(exc)})
            self.fail(fs, job.level_id, "upload", exc, job.script)
            return
        self.audit(fs, job.level_id, "privacy_decision", decision.privacy,
                   {"requested": decision.requested, "final": decision.privacy, "reasons": decision.reasons,
                    "human_approved": self.args.human_approved, "impressum_url": impressum})
        if decision.reasons:
            log.info("[%s] privacy %s -> %s (%s)", job.level_id, decision.requested, decision.privacy,
                     "; ".join(decision.reasons))
        meta = build_metadata(self.profile, job.script, job.tts.chapters, privacy=decision.privacy,
                              cta_url=sheet_url(self.profile, self.run_date, job.level_id), impressum_url=impressum)
        try:
            video_id = self.uploader().upload(job.video, meta)
        except (UploadError, ComplianceError) as exc:
            self.fail(fs, job.level_id, "upload", exc, job.script)
            return
        job.status = "uploaded"
        self.save(fs, job, "upload", privacy=decision.privacy, video_id=video_id,
                  extra={"title": meta.title, "video_path": str(job.video)})
        self.audit(fs, job.level_id, "upload", "pass", {"video_id": video_id, "privacy": decision.privacy})
        log.info("[%s] uploaded %s (%s)", job.level_id, video_id, decision.privacy)
        if decision.privacy != "private" and video_id != "dry-run":
            write_sheet(self.profile, job.script, self.run_date, root=OUTPUT / "pages",
                        chapters=job.tts.chapters, video_url=f"https://youtu.be/{video_id}")

    # -- driver ---------------------------------------------------------------

    def run(self) -> int:
        self.preflight()
        try:
            stories = self.stories()
        except ScriptGenerationError as exc:  # the overview is chosen by the LLM
            log.error("story selection failed: %s", exc)
            return EXIT_ERROR
        if not stories:
            log.warning("no stories to process for %s", self.profile.profile_id)
            return self.exit_code
        for fs, resumed in stories:
            self.profile = expand_profile(self.base_profile, fs)
            log.info("story %s: %s (%d facts, %d dates, full_article=%s)",
                     fs.story_hash, fs.title, len(fs.numbers), len(fs.dates), fs.full_article)
            jobs: list[LevelJob] = []
            for level_id in self.levels:
                if level_id in resumed:
                    jobs.append(resumed[level_id])
                    continue
                if resumed:  # resumed story: don't regenerate levels that already finished
                    continue
                try:
                    job = self.script_and_qa(fs, level_id, may_drop=not jobs)
                except ScriptGenerationError as exc:
                    self.fail(fs, level_id, "script", exc)
                    if isinstance(exc, LLMUnavailableError):
                        log.error("LLM unavailable; stopping (re-run later)")
                        return self.exit_code
                    continue
                if job:
                    fs = job.fs or fs
                    jobs.append(job)
            if not jobs or self.args.until == "qa":
                continue
            for job in self.media(fs, jobs):
                if self.args.until == "upload":
                    self.upload(fs, job)
        self.db.purge_audit(self.profile.profile_id, self.profile.compliance.audit_retention_days)
        return self.exit_code


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:  # pragma: no cover
        pass

    prefer_ipv4()
    try:
        profile = load_profile(args.profile)
        for lvl in args.levels or []:
            profile.level(lvl)  # validate early
    except ConfigError as exc:
        log.error("%s", exc)
        return EXIT_ERROR
    if not profile.enabled and not args.dry_run:
        log.error("profile %s is disabled", profile.profile_id)
        return EXIT_ERROR

    db = get_database(dry_run=args.dry_run)
    try:
        return Pipeline(profile, db, _local_date(profile), args).run()
    except (ComplianceError, UploadError) as exc:
        log.error("preflight failed: %s", exc)
        return EXIT_ERROR
    except IngestError as exc:
        log.error("ingestion failed: %s", exc)
        return EXIT_ERROR
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
