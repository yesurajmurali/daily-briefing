from __future__ import annotations

import json

import pytest
from conftest import make_factsheet, make_script

from dailybriefing import run as run_mod
from dailybriefing.db import MemoryDatabase
from dailybriefing.factcheck import CLAIMS_SCHEMA, apply_claims, check_facts
from dailybriefing.qa import feedback_from_report, run_qa
from dailybriefing.scripts import LLMUnavailableError, MockProvider, ScriptGenerationError

CLAIM = {"quote": "Kritiker warnen", "verdict": "unsupported", "explanation": "no critics in the source"}


class Checker:
    name = "checker"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.calls.append((user, schema, temperature))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_claims_fail_the_report_and_become_feedback(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Kritiker warnen.")
    checker = Checker(json.dumps({"claims": [CLAIM]}))
    report = run_qa(de_profile, fs, script)
    assert report.passed
    checked = apply_claims(report, check_facts(de_profile, fs, script, checker))
    assert not checked.passed and [i.code for i in checked.issues] == ["unsupported_claim"]
    assert any("Kritiker warnen" in note for note in feedback_from_report(checked))
    user, schema, temperature = checker.calls[0]
    assert "Musterhausen" in user and "Kritiker warnen" in user
    assert schema is CLAIMS_SCHEMA and temperature == 0.0


def test_no_claims_keeps_report_passed(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2")
    provider = MockProvider(de_profile, de_profile.level("B2"), fs)
    assert apply_claims(run_qa(de_profile, fs, script), check_facts(de_profile, fs, script, provider)).passed


def test_invalid_answers_fail_closed(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2")
    assert check_facts(de_profile, fs, script, Checker("nope", '{"claims": []}')) == []
    with pytest.raises(ScriptGenerationError):
        check_facts(de_profile, fs, script, Checker("nope", "{}"))
    with pytest.raises(LLMUnavailableError):
        check_facts(de_profile, fs, script, Checker(LLMUnavailableError("down", 503)))


@pytest.mark.parametrize(("bad_rounds", "code", "status"), [(1, 0, "qa_passed"), (99, 2, "qa_failed")])
def test_pipeline_revises_until_facts_are_supported(de_profile, tmp_path, monkeypatch, bad_rounds, code, status):
    """No FFmpeg needed: the pipeline stops after QA."""
    drafts, checks = [], []

    class Provider(MockProvider):
        def generate_json(self, system, user, *, schema=None, temperature=0.7):
            if schema is CLAIMS_SCHEMA:
                checks.append(1)
                return json.dumps({"claims": [CLAIM] if len(checks) <= bad_rounds else []})
            drafts.append(user)
            return super().generate_json(system, user)

    db = MemoryDatabase()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_mod, "load_profile", lambda _: de_profile)
    monkeypatch.setattr(run_mod, "get_database", lambda dry_run: db)
    monkeypatch.setattr(run_mod, "ingest", lambda p, db=None: [make_factsheet(p)])
    monkeypatch.setattr(run_mod, "get_provider", lambda name, *, profile, level, factsheet: Provider(profile, level, factsheet))
    assert run_mod.main(["--profile", "de_b2_c1", "--levels", "B2", "--dry-run", "--until", "qa"]) == code
    assert [r.status for r in db.runs.values()] == [status]
    assert len(drafts) == len(checks) == min(bad_rounds + 1, 3)
    assert "REVISE THIS DRAFT" in drafts[1] and "Kritiker warnen" in drafts[1]
