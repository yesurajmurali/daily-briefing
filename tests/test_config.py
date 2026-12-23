from __future__ import annotations

import pytest
import yaml
from conftest import PROFILES

from dailybriefing.config import ConfigError, list_profiles, load_profile, load_profile_file


def test_profiles_load(de_profile, fr_profile):
    assert de_profile.level_ids == ["B2", "C1"]
    assert fr_profile.enabled is False
    assert [p.profile_id for p in list_profiles(PROFILES)] == ["de_b2_c1"]
    assert len(list_profiles(PROFILES, enabled_only=False)) == 2


def test_unknown_level(de_profile):
    with pytest.raises(ConfigError, match="no level 'A1'"):
        de_profile.level("A1")


def _write_variant(tmp_path, mutate):
    data = yaml.safe_load((PROFILES / "de_b2_c1.yaml").read_text(encoding="utf-8"))
    mutate(data)
    path = tmp_path / "de_b2_c1.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d["compliance"].pop("impressum_url_env"), "impressum_url_env"),
        (lambda d: d["levels"][0].update(badge_color="blue"), "badge_color"),
        (lambda d: d["levels"][0].update(target_words_min=2000), "target_words_min"),
        (lambda d: d["levels"].append(dict(d["levels"][0])), "level ids must be unique"),
        (lambda d: d["episode"].update(sections=d["episode"]["sections"][:2]), "sections"),
        (lambda d: d["language"].update(timezone="Mars/Olympus"), "timezone"),
        (lambda d: d["language"]["month_names"].pop(), "month_names"),
        (lambda d: d["youtube"].update(refresh_token_env="lower-case"), "environment variable"),
        (lambda d: d.update(surprise=True), "surprise"),
        (lambda d: d["compliance"].update(quarantine_action="delete"), "quarantine_action"),
    ],
)
def test_invalid_profiles_rejected(tmp_path, mutate, needle):
    with pytest.raises(ConfigError, match=needle):
        load_profile_file(_write_variant(tmp_path, mutate))


def test_profile_id_must_match_filename(tmp_path):
    path = _write_variant(tmp_path, lambda d: None)
    path.rename(tmp_path / "other.yaml")
    with pytest.raises(ConfigError, match="expected 'other'"):
        load_profile("other", tmp_path)
