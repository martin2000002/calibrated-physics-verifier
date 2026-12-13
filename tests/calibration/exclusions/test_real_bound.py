"""Rule 1.5 read at the upper Clopper-Pearson bound, the second run's fallback. It is off by
default, with the rules, their hash and the evidence of the lower bound unchanged. When on, it keeps
what the lower bound would decide, so a consumer can read the record at its preregistered bounds."""

from __future__ import annotations

from typing import Any

import pytest
from exclusion_cases import inputs, real_fpr, record, rules, rules_raw
from pydantic import ValidationError

from physverify.calibration.exclusions.decision import real_fpr_rule
from physverify.calibration.exclusions.rules import UPPER, ExclusionRules
from physverify.verification.exclusion_record import (
    EXCLUDED_AT_LOWER,
    ExclusionRecord,
    RuleEvidence,
    preregistered_exclusions,
)
from physverify.verification.scope import CheckScope

# physics_iq 3/54: CP [0.012, 0.154]; pisa_real 2/40: CP [0.006, 0.169]. Both lows under 0.10,
# both highs under 0.20: kept either way. 11/54: CP [0.106, 0.335], over both.
QUIET = [real_fpr("physics_iq", "R1", 3, 54), real_fpr("pisa_real", "R1", 2, 360)]
WIDE = [real_fpr("physics_iq", "R1", 6, 54), real_fpr("pisa_real", "R1", 0, 360)]
LOUD = [real_fpr("physics_iq", "R1", 11, 54), real_fpr("pisa_real", "R1", 0, 360)]


def upper(max_fpr_upper: float = 0.20) -> ExclusionRules:
    raw: dict[str, Any] = rules_raw()
    real = {**raw["real"], "bound": UPPER, "max_fpr_upper": max_fpr_upper}
    return ExclusionRules.model_validate({**raw, "real": real})


def test_the_lower_bound_keeps_the_rules_and_their_hash() -> None:
    raw: dict[str, Any] = rules_raw()
    explicit = ExclusionRules.model_validate({**raw, "real": {**raw["real"], "bound": "lower"}})
    assert explicit.sha256() == rules().sha256()
    assert "bound" not in explicit.model_dump(mode="json")["real"]
    assert upper().sha256() != rules().sha256()


@pytest.mark.parametrize(
    "real",
    [{"bound": UPPER}, {"max_fpr_upper": 0.2}, {"bound": "middle", "max_fpr_upper": 0.2}],
)
def test_the_upper_bound_and_its_maximum_go_together(real: dict[str, object]) -> None:
    raw: dict[str, Any] = rules_raw()
    with pytest.raises(ValidationError):
        ExclusionRules.model_validate({**raw, "real": {**raw["real"], **real}})


def _decided(real: list[Any], found_rules: ExclusionRules) -> RuleEvidence:
    (found,) = real_fpr_rule(inputs(real=real), found_rules)
    return found


def test_the_lower_bound_writes_the_evidence_of_before() -> None:
    found = _decided(LOUD, rules())
    assert found.excluded and found.inputs["worst_cp_low"] == pytest.approx(0.1064, abs=1e-3)
    assert not {"bound", "worst_cp_high", EXCLUDED_AT_LOWER} & set(found.inputs)


def test_the_upper_bound_excludes_a_wide_interval_the_lower_bound_keeps() -> None:
    """6/54: CP low 0.042 (kept at the lower bound), high 0.226 (over 0.20)."""
    assert not _decided(WIDE, rules()).excluded
    found = _decided(WIDE, upper())
    assert (found.excluded, found.reason) == (True, "real_fpr_high")
    assert found.inputs["worst_cp_high"] == pytest.approx(0.2263, abs=1e-3)
    assert found.inputs["bound"] == UPPER and found.inputs[EXCLUDED_AT_LOWER] is False
    loud = _decided(LOUD, upper())
    assert loud.excluded and loud.inputs[EXCLUDED_AT_LOWER] is True
    assert not _decided(QUIET, upper()).excluded


def _record(*evidence: RuleEvidence) -> ExclusionRecord:
    excluded = tuple(sorted({e.check_id for e in evidence if e.excluded}))
    return record().model_copy(update={"evidence": evidence, "exclude_checks": excluded}).sealed()


def _evidence(check_id: str, real: list[Any], found_rules: ExclusionRules) -> RuleEvidence:
    return _decided(real, found_rules).model_copy(update={"check_id": check_id})


def test_the_preregistered_reading_of_a_record_decided_at_the_upper_bound() -> None:
    """R4_jump wide (excluded only at the upper bound), R4_size loud, R5a out by rule 1.1."""
    r5a = RuleEvidence(rule="1.1", check_id="R5a", excluded=True, decided=True, reason="weight")
    record = _record(r5a, _evidence("R4_jump", WIDE, upper()), _evidence("R4_size", LOUD, upper()))
    assert record.exclude_checks == ("R4_jump", "R4_size", "R5a")
    assert preregistered_exclusions(record) == ("R4_size", "R5a")
    lower = _record(r5a, _evidence("R4_jump", WIDE, rules()))
    assert preregistered_exclusions(lower) == lower.exclude_checks == ("R5a",)


def test_the_scope_at_its_preregistered_bounds_keeps_its_manual_ids() -> None:
    record = _record(_evidence("R4_jump", WIDE, upper()), _evidence("R4_size", LOUD, upper()))
    scope = CheckScope(exclude_checks=("R2",), manual_deviation="declared").with_record(record)
    assert scope.excluded(time_dependent=False) == {"R2", "R4_jump", "R4_size"}
    preregistered = scope.preregistered()
    assert preregistered.excluded(time_dependent=False) == {"R2", "R4_size"}
    assert preregistered.record == record and preregistered.preregistered() == preregistered
    assert CheckScope().preregistered() == CheckScope()
