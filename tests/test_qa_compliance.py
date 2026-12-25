from __future__ import annotations

from conftest import ARTICLE_DE, make_factsheet, make_script

from dailybriefing.models import SourceRef
from dailybriefing.qa import assess_risk, feedback_from_report, longest_verbatim_run, overlap_ratio, run_qa


def codes(report):
    return {i.code for i in report.issues}


# --- happy path -----------------------------------------------------------


def test_clean_grounded_script_passes(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(
        de_profile, fs, "B2",
        main_text="Laut Example News kostete das Vorhaben 3,5 Millionen Euro, täglich fahren etwa 1.200 Leute dort, "
                  "seit dem 12. März 2025 ist alles offen; im Jahr 2025 soll es 15 Prozent mehr werden.",
    )
    report = run_qa(de_profile, fs, script)
    assert report.passed, report.issues
    assert report.risk.risk_level == "low" and report.risk.quarantine_action == "none"


def test_small_integers_allowed_up_to_configured_max(de_profile):
    fs = make_factsheet(de_profile)
    ok = make_script(de_profile, fs, "B2", main_text="Hier sind 3 Fragen und 5 Wörter.")
    assert run_qa(de_profile, fs, ok).passed
    strict = de_profile.model_copy(update={"qa": de_profile.qa.model_copy(update={"small_integer_allowlist_max": -1})})
    assert "ungrounded_number" in codes(run_qa(strict, fs, ok))


# --- hallucinations ---------------------------------------------------------


def test_hallucinated_number_fails(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Das Projekt kostete 4,2 Millionen Euro.")
    report = run_qa(de_profile, fs, script)
    assert not report.passed
    assert report.ungrounded_numbers == ["4,2"]


def test_reformatted_number_still_grounds_by_value(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Etwa 1200 Menschen fahren dort.")
    assert run_qa(de_profile, fs, script).ungrounded_numbers == []


def test_day_of_date_does_not_ground_bare_number(de_profile):
    fs = make_factsheet(de_profile)  # contains 12. März 2025
    script = make_script(de_profile, fs, "B2", main_text="Es gab 12 Verletzte.")
    assert "12" in run_qa(de_profile, fs, script).ungrounded_numbers


def test_hallucinated_date_fails(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "C1", main_text="Am 14. März 2025 sei der Weg eröffnet worden.")
    report = run_qa(de_profile, fs, script)
    assert report.ungrounded_dates == ["14. März 2025"]
    assert "ungrounded_date" in codes(report)


def test_wrong_year_on_known_day_fails(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Am 12. März 2024 begann alles.")
    assert run_qa(de_profile, fs, script).ungrounded_dates == ["12. März 2024"]


def test_numbers_in_vocab_and_questions_are_checked(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", comprehension_questions=["Wie viel kostete es: 99 Euro?", "b?", "c?"])
    assert "99" in run_qa(de_profile, fs, script).ungrounded_numbers


# --- overlap & verbatim -----------------------------------------------------


def test_verbatim_copy_beyond_limit_fails(de_profile):
    fs = make_factsheet(de_profile)
    copied = "Die Bürgermeisterin erklärte, man wolle den Verkehr in der Innenstadt deutlich beruhigen und gleichzeitig"
    script = make_script(de_profile, fs, "B2", main_text=copied)
    report = run_qa(de_profile, fs, script)
    assert "verbatim_run" in codes(report)
    assert report.longest_verbatim_run == 14
    assert any("Rephrase" in note for note in feedback_from_report(report))


def test_short_quote_within_limit_passes(de_profile):
    fs = make_factsheet(de_profile)
    quote = "man wolle den Verkehr in der Innenstadt deutlich beruhigen"  # 9 words
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2", main_text=quote))
    assert "verbatim_run" not in codes(report)
    assert report.longest_verbatim_run == 9


def test_overlap_ratio_threshold(de_profile):
    fs = make_factsheet(de_profile)
    # Many short (<= 12 word) copied fragments: passes verbatim, fails ratio.
    sentences = [s for s in ARTICLE_DE.split(". ") if s]
    fragments = []
    for s in sentences:
        words = s.split()
        fragments += [" ".join(words[i : i + 10]) + " xyz" for i in range(0, len(words), 10)]
    script = make_script(de_profile, fs, "B2", main_text=" ".join(fragments * 8))
    report = run_qa(de_profile, fs, script)
    assert report.longest_verbatim_run <= de_profile.compliance.max_verbatim_words
    assert "source_overlap" in codes(report)


def test_every_copied_passage_is_reported(de_profile):
    fs = make_factsheet(de_profile)
    words = ARTICLE_DE.split()
    first, second = " ".join(words[:14]), " ".join(words[-15:])
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2", main_text=f"{first} dazwischen eigenes {second}"))
    issue = next(i for i in report.issues if i.code == "verbatim_run")
    assert len(issue.detail["excerpts"]) == 2
    notes = "\n".join(feedback_from_report(report))
    assert all(e in notes for e in issue.detail["excerpts"])


def test_overlap_helpers():
    assert overlap_ratio("a b c d e", "a b c d e", 5) == 1.0
    assert overlap_ratio("a b c d e", "x y z", 5) == 0.0
    assert longest_verbatim_run("q a b c r", "z a b c z") == (3, "a b c")


def test_missing_source_text_fails_closed(de_profile):
    fs = make_factsheet(de_profile, text="").model_copy(update={"summary": "", "source_text": ""})
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2"))
    assert "no_source_text" in codes(report)


# --- sources & structure ----------------------------------------------------


def test_source_attribution_required(de_profile):
    fs = make_factsheet(de_profile)
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2", sources=[]))
    assert "source_attribution" in codes(report)


def test_invented_source_url_fails(de_profile):
    fs = make_factsheet(de_profile)
    sources = [SourceRef(title="x", url=fs.url), SourceRef(title="fake", url="https://invented.example/x")]
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2", sources=sources))
    assert "unknown_source" in codes(report)


def test_word_count_bounds_per_level(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "C1")
    short = script.model_copy(update={"sections": [s.model_copy(update={"text": "kurz"}) for s in script.sections]})
    assert "word_count" in codes(run_qa(de_profile, fs, short))


def test_c1_requires_redemittel(de_profile):
    fs = make_factsheet(de_profile)
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "C1", redemittel=[]))
    assert "redemittel" in codes(report)


def test_section_order_enforced(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2")
    swapped = script.model_copy(update={"sections": list(reversed(script.sections))})
    assert "sections" in codes(run_qa(de_profile, fs, swapped))


# --- quarantine -------------------------------------------------------------


def test_quarantine_private_action(de_profile):
    fs = make_factsheet(de_profile, text=ARTICLE_DE + " Die Polizei meldete eine Festnahme im Mordprozess.")
    risk = assess_risk(de_profile, fs)
    assert risk.risk_level == "high"
    assert set(risk.matched_terms) == {"Festnahme", "Mord"}  # compound "Mordprozess" caught
    assert risk.quarantine_action == "private"
    # Quarantine does not fail QA by itself; it constrains publishing.
    report = run_qa(de_profile, fs, make_script(de_profile, fs, "B2"))
    assert report.passed and report.risk.quarantine_action == "private"


def test_quarantine_skip_action(de_profile):
    comp = de_profile.compliance.model_copy(update={"quarantine_action": "skip"})
    profile = de_profile.model_copy(update={"compliance": comp})
    fs = make_factsheet(profile, title="Betrug bei Radweg-Ausschreibung")
    assert assess_risk(profile, fs).quarantine_action == "skip"


def test_quarantine_matches_script_text_too(de_profile):
    fs = make_factsheet(de_profile)
    script = make_script(de_profile, fs, "B2", main_text="Ein neuer Impfstoff wird erwähnt.")
    assert assess_risk(de_profile, fs, script).matched_terms == ["Impfstoff"]


# --- multi-profile isolation ------------------------------------------------


def test_profiles_use_their_own_keywords(de_profile, fr_profile):
    text = "Une interpellation a eu lieu. Eine Festnahme gab es nicht."
    fs_de = make_factsheet(de_profile, text=text)
    fs_fr = make_factsheet(fr_profile, text=text)
    assert assess_risk(de_profile, fs_de).matched_terms == ["Festnahme"]
    assert assess_risk(fr_profile, fs_fr).matched_terms == ["interpellation"]


def test_profiles_use_their_own_number_format(de_profile, fr_profile):
    # "1.200" is 1200 in German but not a valid grouped number in French.
    text = "Rund 1.200 Menschen."
    assert 1200.0 in make_factsheet(de_profile, text=text).number_values
    assert 1200.0 not in make_factsheet(fr_profile, text=text).number_values


def test_cross_profile_script_rejected(de_profile, fr_profile):
    fs = make_factsheet(de_profile)
    foreign = make_script(fr_profile, make_factsheet(fr_profile), "B2")
    assert "profile_mismatch" in codes(run_qa(de_profile, fs, foreign))


def test_thresholds_are_per_profile(de_profile):
    fs = make_factsheet(de_profile)
    quote = "man wolle den Verkehr in der Innenstadt deutlich beruhigen"  # 9 words
    script = make_script(de_profile, fs, "B2", main_text=quote)
    strict = de_profile.model_copy(update={"compliance": de_profile.compliance.model_copy(update={"max_verbatim_words": 6})})
    assert "verbatim_run" not in codes(run_qa(de_profile, fs, script))
    assert "verbatim_run" in codes(run_qa(strict, fs, script))
