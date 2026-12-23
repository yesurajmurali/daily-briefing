"""Impressum (legal notice) generation and validation.

Operator details are personal data, so they never live in the repo: they come
from a git-ignored ``impressum.yaml`` locally, or from the ``IMPRESSUM_YAML``
secret (the file's full contents) in CI. Legal wording lives in per-jurisdiction
templates under ``legal/templates/``.

    python -m dailybriefing.legal check  --profile de_b2_c1
    python -m dailybriefing.legal build  --profile de_b2_c1 [--out output/pages/impressum.md]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from string import Template

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .config import ConfigError, ProfileConfig, load_profile

IMPRESSUM_YAML_ENV = "IMPRESSUM_YAML"
IMPRESSUM_FILE_ENV = "IMPRESSUM_FILE"
DEFAULT_FILE = Path("impressum.yaml")
TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "legal" / "templates"

_EMAIL = re.compile(r"^[^@\s<>]+@[^@\s<>]+\.[A-Za-z]{2,}$")
_PLACEHOLDER = re.compile(r"<[^<>]+>")
# A PO box is not a valid address for service of legal documents.
_PO_BOX = re.compile(r"\b(post\s*fach|p\.?\s*o\.?\s*box|postbox|boîte\s+postale|apartado)\b", re.IGNORECASE)


class ImpressumError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    @field_validator("*", mode="after")
    @classmethod
    def _no_placeholder(cls, value):
        if isinstance(value, str) and _PLACEHOLDER.search(value):
            raise ValueError(f"still contains a placeholder: {value!r} (replace the <...> text)")
        return value


class Operator(_Strict):
    name: str = Field(min_length=3)
    business_name: str | None = None
    street: str = Field(min_length=3)
    postal_code: str = Field(min_length=2)
    city: str = Field(min_length=2)
    country: str = Field(min_length=2)


    @field_validator("street")
    @classmethod
    def _not_po_box(cls, v: str) -> str:
        if _PO_BOX.search(v):
            raise ValueError("a PO box is not a valid address for legal mail; use a street address")
        return v


class Contact(_Strict):
    email: str
    phone: str | None = None
    contact_form_url: str | None = None


    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        if not _EMAIL.match(v):
            raise ValueError(f"not a valid email address: {v!r}")
        return v

    @field_validator("contact_form_url")
    @classmethod
    def _url(cls, v: str | None) -> str | None:
        if v and not v.startswith("https://"):
            raise ValueError("contact_form_url must be an https:// URL")
        return v

    @model_validator(mode="after")
    def _second_channel(self) -> "Contact":
        if not (self.phone or self.contact_form_url):
            raise ValueError("besides email, a second fast contact channel is required (phone or contact_form_url)")
        return self


class Responsible(_Strict):
    name: str = Field(min_length=3)
    address: str = Field(min_length=8)



class ImpressumConfig(_Strict):
    operator: Operator
    contact: Contact
    vat_id: str | None = None
    responsible_for_content: Responsible | None = None



def load_impressum(path: Path | None = None) -> ImpressumConfig:
    """Load from IMPRESSUM_YAML (contents), else IMPRESSUM_FILE / impressum.yaml."""
    raw = os.getenv(IMPRESSUM_YAML_ENV)
    source = f"${IMPRESSUM_YAML_ENV}"
    if not raw:
        path = path or Path(os.getenv(IMPRESSUM_FILE_ENV) or DEFAULT_FILE)
        if not path.is_file():
            raise ImpressumError(
                f"no Impressum details: copy legal/impressum.example.yaml to {path} and fill it in, "
                f"or set ${IMPRESSUM_YAML_ENV}"
            )
        raw, source = path.read_text(encoding="utf-8"), str(path)
    try:
        data = yaml.safe_load(raw)
        return ImpressumConfig.model_validate(data)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ImpressumError(f"invalid Impressum details in {source}:\n{exc}") from exc


def _template_for(profile: ProfileConfig, templates_dir: Path) -> Template:
    for jurisdiction in profile.compliance.jurisdictions:
        candidate = templates_dir / f"impressum_{jurisdiction}.md"
        if candidate.is_file():
            return Template(candidate.read_text(encoding="utf-8"))
    raise ImpressumError(
        f"no Impressum template for jurisdictions {profile.compliance.jurisdictions} in {templates_dir}"
    )


def _lines(*parts: str | None) -> str:
    # Two trailing spaces = Markdown line break.
    return "  \n".join(p for p in parts if p)


def render_impressum(profile: ProfileConfig, imp: ImpressumConfig, templates_dir: Path = TEMPLATES_DIR) -> str:
    op, c = imp.operator, imp.contact
    operator_block = _lines(op.business_name, op.name, op.street, f"{op.postal_code} {op.city}", op.country)
    contact_block = _lines(
        f"E-Mail: [{c.email}](mailto:{c.email})",
        f"Telefon: {c.phone}" if c.phone else None,
        f"Kontaktformular: [{c.contact_form_url}]({c.contact_form_url})" if c.contact_form_url else None,
    )
    vat_block = f"\n## Umsatzsteuer-ID\n\nUmsatzsteuer-Identifikationsnummer gemäß § 27a UStG: {imp.vat_id}\n" if imp.vat_id else ""
    resp = imp.responsible_for_content
    responsible_block = (
        _lines(resp.name, resp.address) if resp
        else _lines(op.name, f"{op.street}, {op.postal_code} {op.city}, {op.country}")
    )
    text = _template_for(profile, templates_dir).substitute(
        operator_block=operator_block,
        contact_block=contact_block,
        vat_block=vat_block,
        responsible_block=responsible_block,
        disclosure_footer=" ".join(profile.framing.disclosure_footer.split()),
    )
    if _PLACEHOLDER.search(text):
        raise ImpressumError("rendered Impressum still contains <...> placeholders")
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dailybriefing.legal", description="Build or check the Impressum page.")
    p.add_argument("command", choices=["check", "build"])
    p.add_argument("--profile", required=True)
    p.add_argument("--file", type=Path, help="details file (default: impressum.yaml)")
    p.add_argument("--out", type=Path, default=Path("output/pages/impressum.md"))
    args = p.parse_args(argv)
    try:
        profile = load_profile(args.profile)
        text = render_impressum(profile, load_impressum(args.file))
    except (ConfigError, ImpressumError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.command == "build":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print("Impressum details OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
