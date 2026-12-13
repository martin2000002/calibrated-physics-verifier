"""``[vlm_comparison] part2_required``: the real sets Part 2 needs, each a real set of ``sets``."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from settings_factory import SettingsFactory

from physverify.baselines.settings import VlmComparisonSettings, load_vlm_comparison
from physverify.core.errors import ConfigError

SETTINGS: dict[str, Any] = {
    "clean_fpr": 0.1,
    "max_uninterpretable": 0.1,
    "real_fpr": 0.1,
    "real_fpr_upper": 0.2,
    "agreement_partition": "v2",
    "pairs": {"n": 10, "seed": 0, "ci": 0.95},
    "agreement": {"n": 10, "seed": 0, "ci": 0.95},
    "judges": {},
    "sets": {
        "kubric_fresh": {"part": "kubric", "caption": "Objects move."},
        "own_real": {"part": "real", "caption": "Objects move."},
        "idph_collision": {"part": "real", "caption": "Balls collide."},
        "objectron_fresh": {"part": "real", "caption": "Objects rest."},
    },
}
SECOND_RUN = ("own_real", "idph_collision", "objectron_fresh")


def config(required: list[str]) -> VlmComparisonSettings:
    return VlmComparisonSettings.model_validate({**SETTINGS, "part2_required": required})


def test_the_committed_list_is_the_second_runs_and_every_second_run_set_may_be_required(
    make_settings: SettingsFactory,
) -> None:
    """The freeze fixed the list without own_real, whose batch was not recorded; the default
    reads whatever real sets Part 2 is given."""
    committed = load_vlm_comparison(make_settings())
    assert committed.part2_required == SECOND_RUN[1:]
    assert not set(committed.part2_required) & set(committed.null_datasets)
    assert VlmComparisonSettings.model_fields["part2_required"].default == ()
    for name in SECOND_RUN:
        assert committed.set_of(name, "real").caption
    listed = f"vlm_comparison.part2_required={list(SECOND_RUN)}"
    assert load_vlm_comparison(make_settings(listed)).part2_required == SECOND_RUN
    without_own = f"vlm_comparison.part2_required={list(SECOND_RUN[1:])}"
    assert load_vlm_comparison(make_settings(without_own)).part2_required == SECOND_RUN[1:]


@pytest.mark.parametrize(
    ("required", "message"),
    [
        (["own_real", "own_real"], "part2_required repeats"),
        (["kubric_fresh"], "not real sets"),
        (["physics_iq_views_2"], "not real sets"),
    ],
)
def test_a_required_set_repeated_or_not_a_real_set_is_refused(
    required: list[str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        config(required)


@pytest.mark.parametrize("reading", ["configured", "v3"])
def test_a_required_set_the_null_is_set_on_is_refused(reading: str) -> None:
    """u_B1 set on a required set would leave it in-sample, unjudged, so Part 2 is not evaluable."""
    null = {
        "null_source": "real_clean",
        "null_datasets": ["idph_collision"],
        "null_combine": "strictest",
    }
    on = null if reading == "configured" else {"v3": {"vote": "centre", "clean_fpr": 0.1, **null}}
    with pytest.raises(ValidationError, match="which u_B1 is set on"):
        VlmComparisonSettings.model_validate(
            {**SETTINGS, **on, "part2_required": ["idph_collision", "objectron_fresh"]}
        )
    beside = {**SETTINGS, **on, "part2_required": ["own_real", "objectron_fresh"]}
    assert VlmComparisonSettings.model_validate(beside).part2_required == (
        "own_real",
        "objectron_fresh",
    )


def test_the_committed_config_refuses_a_required_null_set(make_settings: SettingsFactory) -> None:
    null = (
        "vlm_comparison.null_source='real_clean'",
        "vlm_comparison.null_datasets=['physics_iq', 'idph_dev']",
        "vlm_comparison.null_combine='strictest'",
    )
    with pytest.raises(ConfigError, match="which u_B1 is set on"):
        load_vlm_comparison(make_settings(*null, "vlm_comparison.part2_required=['idph_dev']"))
