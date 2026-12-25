from __future__ import annotations

import json
import re

import pytest
from conftest import make_factsheet, make_script

from dailybriefing import run as run_mod
from dailybriefing.db import MemoryDatabase
from dailybriefing.factcheck import CHECK_SCHEMA, apply_claims, batches, check_facts, split_sentences
from dailybriefing.qa import feedback_from_report, run_qa
from dailybriefing.scripts import LLMUnavailableError, MockProvider, ScriptGenerationError

BAD = "Kritiker warnen."


def _numbers(user):
    return re.findall(r"^\[(\d+)\] (.*)$", user, re.MULTILINE)


def _answer(user, bad=()):
    return json.dumps({"checks": [
        {"n": int(n), "evidence": "geheim", "verdict": "unsupported" if s in bad else "supported",
         "explanation": "no critics in the source" if s in bad else ""} for n, s in _numbers(user)]})


class Checker:
    name = "checker"

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.calls.append((user, schema, temperature))
        return self.reply(user)


def _script(profile):
    fs = make_factsheet(profile)
    script = make_script(profile, fs, "B2", main_text=f"Alles gut. {BAD}")
    return fs, script.model_copy(update={"summary": f"Kurz. {BAD}"})


def test_sentences_keep_dates_together():
    assert split_sentences("Am 25. April wird gewählt. Warum?\nDarum!") == ["Am 25. April wird gewählt.", "Warum?", "Darum!"]


def test_batches_cover_every_sentence_once():
    sentences = ["eins zwei drei."] * 7
    result = batches(sentences, 7)
    assert [len(b) for b in result] == [2, 2, 2, 1]
    assert [n for b in result for n, _ in b] == list(range(1, 8))


def test_claims_fail_the_report_and_become_feedback(de_profile):
    fs, script = _script(de_profile)
    checker = Checker(lambda user: _answer(user, bad=[BAD]))
    report = run_qa(de_profile, fs, script)
    assert report.passed
    checked = apply_claims(report, check_facts(de_profile, fs, script, checker))
    assert not checked.passed and {i.code for i in checked.issues} == {"unsupported_claim"}
    assert any(BAD in note for note in feedback_from_report(checked))
    assert "geheim" not in checked.model_dump_json()  # source wording is never stored
    assert len(checker.calls) > 1
    for user, schema, temperature in checker.calls:
        assert "Musterhausen" in user and schema is CHECK_SCHEMA and temperature == 0.0


def test_no_claims_keeps_report_passed(de_profile):
    fs, script = _script(de_profile)
    provider = MockProvider(de_profile, de_profile.level("B2"), fs)
    assert apply_claims(run_qa(de_profile, fs, script), check_facts(de_profile, fs, script, provider)).passed


def test_skipped_sentences_are_asked_again_then_fail_closed(de_profile):
    fs, script = _script(de_profile)

    def skipping(user):
        data = json.loads(_answer(user))
        return json.dumps({"checks": data["checks"][:-1]})

    checker = Checker(lambda user: skipping(user) if len(checker.calls) == 1 else _answer(user))
    assert check_facts(de_profile, fs, script, checker) == []
    for reply in (skipping, lambda user: "nope"):
        with pytest.raises(ScriptGenerationError):
            check_facts(de_profile, fs, script, Checker(reply))


def test_outage_is_raised(de_profile):
    fs, script = _script(de_profile)

    def down(user):
        raise LLMUnavailableError("down", 503)

    with pytest.raises(LLMUnavailableError):
        check_facts(de_profile, fs, script, Checker(down))


@pytest.mark.parametrize(("bad_rounds", "code", "status"), [(1, 0, "qa_passed"), (99, 2, "qa_failed")])
def test_pipeline_revises_until_facts_are_supported(de_profile, tmp_path, monkeypatch, bad_rounds, code, status):
    """No FFmpeg needed: the pipeline stops after QA."""
    drafts, checks = [], []

    class Provider(MockProvider):
        def generate_json(self, system, user, *, schema=None, temperature=0.7):
            if schema is CHECK_SCHEMA:
                if _numbers(user)[0][0] == "1":
                    checks.append(1)
                first = _numbers(user)[0][1]
                return _answer(user, bad=[first] if len(checks) <= bad_rounds else [])
            if schema is not None:
                return super().generate_json(system, user, schema=schema)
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
    assert len(drafts) == len(checks) == min(bad_rounds + 1, 4)
    assert "REVISE THIS DRAFT" in drafts[1] and "no critics in the source" in drafts[1]
