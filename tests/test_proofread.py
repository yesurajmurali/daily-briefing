from __future__ import annotations

import json

import pytest
from conftest import make_factsheet, make_script

from dailybriefing import run as run_mod
from dailybriefing.db import MemoryDatabase
from dailybriefing.proofread import PROOFREAD_SCHEMA, Correction, apply_corrections, proofread
from dailybriefing.scripts import MockProvider, ScriptGenerationError, fix_spelling


class Proofreader:
    name = "proofreader"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate_json(self, system, user, *, schema=None, temperature=0.7):
        self.calls.append((system, user, schema, temperature))
        return self.answers.pop(0)


def _answer(corrections=(), unanswerable=()):
    return json.dumps({"corrections": [{"wrong": w, "right": r, "reason": "x"} for w, r in corrections],
                       "unanswerable": [{"question": q, "reason": "not stated"} for q in unanswerable]})


@pytest.mark.parametrize(("swiss", "german"), [
    ("der Verstoss, die Verstösse", None),
    ("Regelverstoss und Anstoss", "Regelverstoß und Anstoß"),
    ("äusserst grosse Strassen", "äußerst große Straßen"),
    ("Ausserdem hiess es schliesslich, dass es grösstenteils verhältnismässig heiss sei.",
     "Außerdem hieß es schließlich, dass es größtenteils verhältnismäßig heiß sei."),
    ("Massnahmen und Massstab, dreissig, draussen", "Maßnahmen und Maßstab, dreißig, draußen"),
])
def test_swiss_spelling_is_fixed(de_profile, swiss, german):
    assert fix_spelling(de_profile, swiss) == (german or "der Verstoß, die Verstöße")


@pytest.mark.parametrize("text", [
    "Preissteigerung, Beweisstück, Kreisstadt, Reisschale, Auslandspass",
    "Fluss, Schloss, Einfluss, müssen, dass, Wasser, Masse, Klasse, Prozess, Interesse",
    "aussenden, aussehen, aussetzen, Aussage, weissagen",
    "Peter Weiss, David Grossman, Herr Gross, Strauss",
    "Großbritannien, Straße, außer",
])
def test_correct_words_and_names_are_untouched(de_profile, text):
    assert fix_spelling(de_profile, text) == text


def test_corrections_are_applied_everywhere_as_whole_words(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Er warft vor. Der Entwarft bleibt.")
    script = script.model_copy(update={"comprehension_questions": ["Wer warft?", "b?", "c?"]})
    corrected, applied = apply_corrections(script, [
        Correction(wrong="warft", right="wirft"), Correction(wrong="fehlt hier", right="egal")])
    assert corrected.sections[1].text.startswith("Er wirft vor. Der Entwarft bleibt.")
    assert corrected.comprehension_questions[0] == "Wer wirft?"
    assert [c.wrong for c in applied] == ["warft"]


def test_corrections_never_change_numbers(de_profile):
    script = make_script(de_profile, make_factsheet(de_profile), "B2", main_text="Rund 1.200 Menschen.")
    corrected, applied = apply_corrections(script, [Correction(wrong="1.200 Menschen", right="1.300 Menschen")])
    assert corrected == script and applied == []


def test_proofread_retries_invalid_answer_then_fails_closed(de_profile):
    script = make_script(de_profile, make_factsheet(de_profile), "B2", main_text="Er warft vor.")
    provider = Proofreader("nope", _answer([("warft", "wirft")]))
    corrected, result = proofread(de_profile, script, provider)
    assert "Er wirft vor." in corrected.sections[1].text and len(result.corrections) == 1
    system, user, schema, temperature = provider.calls[0]
    assert de_profile.language.spelling_note in system and "Er warft vor." in user
    assert schema is PROOFREAD_SCHEMA and temperature == 0.0
    with pytest.raises(ScriptGenerationError):
        proofread(de_profile, script, Proofreader("nope", "{}"))


def test_pipeline_stores_corrected_script_and_replaces_unanswerable_questions(de_profile, tmp_path, monkeypatch):
    drafts, reads = [], []

    class Provider(MockProvider):
        def generate_json(self, system, user, *, schema=None, temperature=0.7):
            if schema is PROOFREAD_SCHEMA:
                reads.append(user)
                return _answer([("mock summary line two", "verbesserte Zeile")], ["question0?"] if len(reads) == 1 else [])
            if schema is None:
                drafts.append(user)
            return super().generate_json(system, user, schema=schema)

    db = MemoryDatabase()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_mod, "load_profile", lambda _: de_profile)
    monkeypatch.setattr(run_mod, "get_database", lambda dry_run: db)
    monkeypatch.setattr(run_mod, "ingest", lambda p, db=None: [make_factsheet(p)])
    monkeypatch.setattr(run_mod, "get_provider", lambda name, *, profile, level, factsheet: Provider(profile, level, factsheet))
    assert run_mod.main(["--profile", "de_b2_c1", "--levels", "B2", "--dry-run", "--until", "qa"]) == 0
    assert len(drafts) == 2 and "question0?" in drafts[1] and "does not answer it" in drafts[1]
    run = next(iter(db.runs.values()))
    assert run.status == "qa_passed" and "verbesserte Zeile" in run.details["script"]["summary"]
    assert [a.event for a in db.audit].count("proofread") == 2
