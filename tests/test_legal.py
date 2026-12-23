from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dailybriefing.legal import ImpressumError, load_impressum, main, render_impressum

EXAMPLE = Path(__file__).resolve().parents[1] / "legal" / "impressum.example.yaml"

VALID = {
    "operator": {"name": "Erika Mustermann", "business_name": None, "street": "Musterstraße 1",
                 "postal_code": "12345", "city": "Musterstadt", "country": "Deutschland"},
    "contact": {"email": "kontakt@example.org", "phone": "+49 30 1234567", "contact_form_url": None},
    "vat_id": None,
    "responsible_for_content": None,
}


def _write(tmp_path, data) -> Path:
    path = tmp_path / "impressum.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def _variant(**changes):
    data = yaml.safe_load(yaml.safe_dump(VALID))
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        data[section][key] = value
    return data


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("IMPRESSUM_YAML", raising=False)
    monkeypatch.delenv("IMPRESSUM_FILE", raising=False)


def test_renders_german_impressum(de_profile, tmp_path):
    text = render_impressum(de_profile, load_impressum(_write(tmp_path, VALID)))
    assert "Angaben gemäß § 5 DDG" in text
    assert "Erika Mustermann" in text and "12345 Musterstadt" in text
    assert "mailto:kontakt@example.org" in text and "Telefon: +49 30 1234567" in text
    assert "§ 18 Abs. 2 MStV" in text
    assert "Umsatzsteuer" not in text  # no VAT id given
    assert "Lernmaterial für Sprachlernende" in text  # framing.disclosure_footer


def test_optional_fields(de_profile, tmp_path):
    data = yaml.safe_load(yaml.safe_dump(VALID))
    data["vat_id"] = "DE123456789"
    data["responsible_for_content"] = {"name": "Max Muster", "address": "Weg 2, 54321 Ort, Deutschland"}
    text = render_impressum(de_profile, load_impressum(_write(tmp_path, data)))
    assert "DE123456789" in text and "Max Muster" in text


def test_example_file_is_rejected_until_filled_in(tmp_path):
    with pytest.raises(ImpressumError, match="placeholder"):
        load_impressum(EXAMPLE)


@pytest.mark.parametrize(
    "changes, needle",
    [
        ({"operator__street": "Postfach 1234"}, "PO box"),
        ({"operator__street": "PO Box 77"}, "PO box"),
        ({"contact__email": "not-an-email"}, "email"),
        ({"contact__phone": None}, "second fast contact channel"),
        ({"contact__contact_form_url": "http://insecure.example"}, "https"),
        ({"operator__city": "<Ort>"}, "placeholder"),
    ],
)
def test_invalid_details_rejected(tmp_path, changes, needle):
    with pytest.raises(ImpressumError, match=needle):
        load_impressum(_write(tmp_path, _variant(**changes)))


def test_contact_form_counts_as_second_channel(tmp_path):
    data = _variant(contact__phone=None, contact__contact_form_url="https://example.org/kontakt")
    assert load_impressum(_write(tmp_path, data)).contact.contact_form_url


def test_loads_from_env_secret(monkeypatch):
    monkeypatch.setenv("IMPRESSUM_YAML", yaml.safe_dump(VALID, allow_unicode=True))
    assert load_impressum(Path("does-not-exist.yaml")).operator.name == "Erika Mustermann"


def test_missing_file_gives_setup_hint(tmp_path):
    with pytest.raises(ImpressumError, match="impressum.example.yaml"):
        load_impressum(tmp_path / "missing.yaml")


def test_no_template_for_jurisdiction(de_profile, tmp_path):
    other = de_profile.model_copy(update={"compliance": de_profile.compliance.model_copy(update={"jurisdictions": ["XX"]})})
    with pytest.raises(ImpressumError, match="no Impressum template"):
        render_impressum(other, load_impressum(_write(tmp_path, VALID)))


def test_cli_build(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    out = tmp_path / "impressum.md"
    assert main(["build", "--profile", "de_b2_c1", "--file", str(_write(tmp_path, VALID)), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("---\ntitle: Impressum")
    assert main(["check", "--profile", "de_b2_c1", "--file", str(EXAMPLE)]) == 1
