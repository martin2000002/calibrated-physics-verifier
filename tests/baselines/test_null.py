"""The null of u_B1: the calibration set's clean clips as before, or real development sets combined
by their strictest cut (never pooled), recorded in ``cuts.json`` with keys a reader of the old file
never sees."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from physverify.baselines.null import CutBasis, NullValues, null_cuts
from physverify.baselines.records import Cuts, NullSet
from physverify.baselines.settings import (
    KUBRIC_CLEAN,
    POOLED,
    REAL_CLEAN,
    SECTION,
    STRICTEST,
    VlmComparisonSettings,
)
from physverify.baselines.stats import clean_cut
from physverify.config.models import validated
from physverify.core.errors import ConfigError, MissingInputError

SHA = "a" * 64
BASIS = CutBasis("kubric_synthetic", SHA, frozenset({"R5b", "R4_jump"}), "centre")
PHYSICS_IQ = NullValues("physics_iq", "full", (0.30, None, 0.10, 0.20, 0.50))
PISA = NullValues("pisa_real", "full", (0.90, 0.40, 0.60, 0.70, 0.80, 0.05))
SETTINGS: dict[str, Any] = {
    "clean_fpr": 0.1,
    "max_uninterpretable": 0.1,
    "real_fpr": 0.1,
    "real_fpr_upper": 0.2,
    "agreement_partition": "v2",
    "pairs": {"n": 10, "seed": 0, "ci": 0.95},
    "agreement": {"n": 10, "seed": 0, "ci": 0.95},
    "judges": {},
    "sets": {},
}
REAL = {
    "null_source": REAL_CLEAN,
    "null_datasets": ["physics_iq", "pisa_real"],
    "null_combine": STRICTEST,
}


def config(**null: Any) -> VlmComparisonSettings:
    return VlmComparisonSettings.model_validate({**SETTINGS, **null})


def test_the_calibration_null_writes_the_cuts_of_before_and_its_vote() -> None:
    values = (0.4, None, 0.1, 0.3, 0.2)
    found = null_cuts(config(), [NullValues("kubric_synthetic", "full", values)], BASIS)
    before = Cuts(
        u_b1=clean_cut([0.4, 0.1, 0.3, 0.2], 0.1),
        clean_fpr=0.1,
        n_clean=4,
        calibration_dataset="kubric_synthetic",
        calibration_sha256=SHA,
        excluded_checks=("R4_jump", "R5b"),
    )
    written = json.loads(found.to_json())
    assert written.pop("vote") == "centre" and written == json.loads(before.to_json())
    assert not {"null_source", "null_sets", "null_combine", "v3"} & set(written)
    assert Cuts.model_validate_json(before.to_json()).vote is None


def test_the_strictest_real_null_keeps_every_set_within_its_share() -> None:
    """Per set: physics_iq 0.5, pisa_real 0.9; the cut is the larger, above every pooled value."""
    found = null_cuts(config(**REAL), [PHYSICS_IQ, PISA], BASIS)
    assert found.u_b1 == 0.9 and found.n_clean == 10
    assert (found.null_source, found.null_combine) == (REAL_CLEAN, STRICTEST)
    assert found.null_sets == (
        NullSet(dataset="physics_iq", subset="full", clips=5, n=4, cut=0.5, flagged=0),
        NullSet(dataset="pisa_real", subset="full", clips=6, n=6, cut=0.9, flagged=0),
    )
    lone = NullValues("objectron_train", "full", (None, None))
    assert null_cuts(config(**REAL), [PISA, lone], BASIS).u_b1 is None


def test_the_cut_never_falls_below_the_calibration_set_cut() -> None:
    """A real null with the calibration set as one more set: the cut is at least that set's."""
    calibration = NullValues("kubric_synthetic", "full", (0.95, 0.2, 0.3, 0.1, 0.4))
    found = null_cuts(config(**REAL), [PHYSICS_IQ, PISA, calibration], BASIS)
    assert found.u_b1 == clean_cut(calibration.scored, 0.1) == 0.95
    assert [s.dataset for s in found.null_sets] == ["physics_iq", "pisa_real", "kubric_synthetic"]
    assert [s.flagged for s in found.null_sets] == [0, 0, 0]


def test_a_null_set_with_too_few_scored_clips_stops_the_cut() -> None:
    with pytest.raises(MissingInputError, match=r"fewer than 5 clips .*: physics_iq \(4\)"):
        null_cuts(config(**REAL, null_min_scored=5), [PHYSICS_IQ, PISA], BASIS)
    assert null_cuts(config(**REAL, null_min_scored=4), [PHYSICS_IQ, PISA], BASIS).n_clean == 10


def test_cuts_without_the_null_keys_read_as_the_calibration_null() -> None:
    old = json.loads(null_cuts(config(), [PHYSICS_IQ], BASIS).to_json())
    read = Cuts.model_validate(old)
    assert (read.null_source, read.null_sets, read.null_combine) == (KUBRIC_CLEAN, (), POOLED)
    real = null_cuts(config(**REAL), [PHYSICS_IQ, PISA], BASIS)
    assert Cuts.model_validate_json(real.to_json()) == real


def test_the_default_null_is_the_calibration_set() -> None:
    found = config()
    assert (found.null_source, found.null_datasets) == (KUBRIC_CLEAN, ())
    assert (found.null_combine, found.null_min_scored) == (POOLED, 0)


@pytest.mark.parametrize(
    "null",
    [
        {"null_source": REAL_CLEAN, "null_combine": STRICTEST},
        {"null_source": REAL_CLEAN, "null_datasets": ["physics_iq"]},
        {**REAL, "null_combine": POOLED},
        {"null_source": KUBRIC_CLEAN, "null_datasets": ["physics_iq"]},
        {**REAL, "null_datasets": ["physics_iq", "physics_iq"]},
        {**REAL, "null_source": "real_dirty"},
        {**REAL, "null_combine": "mean"},
        {**REAL, "null_min_scored": -1},
    ],
)
def test_a_null_without_its_sets_with_stray_ones_or_pooled_is_refused(
    null: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        config(**null)


def test_a_pooled_real_null_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="null_combine = 'strictest'"):
        validated(VlmComparisonSettings, {**SETTINGS, **REAL, "null_combine": POOLED}, SECTION)
