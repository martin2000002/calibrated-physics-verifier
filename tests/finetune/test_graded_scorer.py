"""The graded score: a calibrated violation probability per check that orders severity, decided or
not, so candidates of one prompt with the same verdicts still rank."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

CALIBRATION_TESTS = str(Path(__file__).resolve().parent.parent / "calibration")
if CALIBRATION_TESTS not in sys.path:
    sys.path.insert(0, CALIBRATION_TESTS)

from settings_factory import SettingsFactory  # noqa: E402
from stratum_cases import check_calibration, stratum_model, write_artifact  # noqa: E402
from wiring import active_checks_hash, checks  # noqa: E402

from physverify.baselines.settings import load_vlm_comparison  # noqa: E402
from physverify.calibration.api import calibration_api  # noqa: E402
from physverify.calibration.apply import stratum_k_sigma  # noqa: E402
from physverify.calibration.artifact import CheckCalibration  # noqa: E402
from physverify.calibration.artifact_io import Stratum, default_artifact_path  # noqa: E402
from physverify.config.models import Settings  # noqa: E402
from physverify.core.errors import ConfigError, UsageError  # noqa: E402
from physverify.finetune.scorers._base import AggregateScore  # noqa: E402
from physverify.finetune.scorers.graded import (  # noqa: E402
    CENTRE,
    GUARANTEED,
    NO_GRADED,
    VOTE_TAG,
    GradedScorer,
    GradedScoreSettings,
    VoteAt,
    graded_score,
    graded_score_settings,
    monotonicity_weight,
    stratum_weights,
    vote_k_sigma,
)
from physverify.schema.checks import AbstainReason, CheckResult, Verdict  # noqa: E402
from physverify.stats.intervals import Ci  # noqa: E402

Result = Callable[..., CheckResult]
API = calibration_api()
K_SIGMA = 2.0
"""The k of ``stratum_model``."""
CENTRE_BITS = {
    "score": "0x1.f18f05612f4a7p-3",
    "sigma": "0x1.00b1000752bc7p-3",
    "R1": "0x1.e66bdb1aca090p-2",
    "R2": "0x1.9258f68070e5dp-1",
    "R4_jump": "0x1.9c541dac42239p-18",
}
"""``_mixed`` scored before the vote was configurable, to the last bit."""


def _ordering(check: CheckCalibration, low: float | None) -> CheckCalibration:
    mono = check.monotonicity.model_copy(
        update={
            "kendall_tau_b": None if low is None else low + 0.1,
            "ci": Ci(low=low, high=None if low is None else low + 0.2),
        }
    )
    return check.model_copy(update={"monotonicity": mono})


def _stratum(**lows: float | None) -> Stratum:
    calibrated = {
        c: _ordering(check_calibration(tau=1.0, b=2.0, scale=1.0), lo) for c, lo in lows.items()
    }
    return Stratum(model=stratum_model(calibrated), source="test", artifact=None)


def _score(
    stratum: Stratum, results: list[CheckResult], only: frozenset[str] | None = None
) -> float:
    found = graded_score(
        API, results, stratum, stratum_weights(stratum, monotonicity_weight), only, vote=CENTRE
    )
    assert found.score is not None
    return found.score


def _crossing(
    make_result: Result, check_id: str, magnitude: float, sigma: float = 0.1
) -> CheckResult:
    result = make_result(check_id, Verdict.ABSTAIN, magnitude, 1.0, sigma)
    return dataclasses.replace(result, abstain_reason=AbstainReason.INTERVAL_CROSSES_THRESHOLD)


def test_the_weight_is_the_lower_bound_of_the_within_scene_ordering_normalised() -> None:
    weights = stratum_weights(_stratum(R1=0.8, R2=0.4, R3a=-0.2, R5a=None), monotonicity_weight)
    assert weights == {"R1": 1.0, "R2": 0.5, "R3a": 0.0, "R5a": 0.0}


def test_the_score_falls_strictly_with_the_magnitude(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    scores = [
        _score(stratum, [make_result("R1", Verdict.PASS, m, 1.0, 0.1)]) for m in (0.2, 0.6, 1.4)
    ]
    assert scores[0] > scores[1] > scores[2]


def test_an_interval_that_crosses_tau_still_grades_and_ranks(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    low = graded_score(API, [_crossing(make_result, "R1", 0.9)], stratum, {"R1": 1.0}, vote=CENTRE)
    high = graded_score(API, [_crossing(make_result, "R1", 1.1)], stratum, {"R1": 1.0}, vote=CENTRE)
    assert low.decided == high.decided == frozenset({"R1"})
    assert low.score is not None and high.score is not None and low.score > high.score
    assert (low.n_failed, high.n_failed) == (0, 1)


def test_a_structural_abstention_does_not_grade(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    missing = make_result("R1", Verdict.ABSTAIN, 0.3, 1.0, 0.1)
    found = graded_score(API, [missing], stratum, {"R1": 1.0}, vote=CENTRE)
    assert (found.score, found.abstained, found.reason) == (None, True, NO_GRADED)
    assert found.coverage == 0.0


def test_a_check_that_does_not_order_severity_has_no_vote(make_result: Result) -> None:
    stratum = _stratum(R1=0.5, R2=-0.1)
    weights = stratum_weights(stratum, monotonicity_weight)
    found = graded_score(
        API,
        [
            make_result("R1", Verdict.PASS, 0.2, 1.0, 0.1),
            make_result("R2", Verdict.FAIL, 5.0, 1.0, 0.1),
        ],
        stratum,
        weights,
        vote=CENTRE,
    )
    assert found.decided == frozenset({"R1"}) and found.coverage == 1.0


def test_only_restricts_to_the_common_checks(make_result: Result) -> None:
    stratum = _stratum(R1=0.5, R2=0.5)
    results = [
        make_result("R1", Verdict.PASS, 0.2, 1.0, 0.1),
        make_result("R2", Verdict.FAIL, 2.0, 1.0, 0.1),
    ]
    alone = _score(stratum, results[:1])
    assert _score(stratum, results, only=frozenset({"R1"})) == pytest.approx(alone)
    assert _score(stratum, results) < alone


def test_the_largest_subject_grades(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    pair = [
        make_result("R1", Verdict.PASS, 0.2, 1.0, 0.1),
        make_result("R1", Verdict.PASS, 0.7, 1.0, 0.1),
    ]
    assert _score(stratum, pair) == pytest.approx(_score(stratum, pair[1:]))


def test_sigma_is_the_delta_method_of_the_score(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    weights = {"R1": 1.0}
    m, s, h = 0.8, 0.1, 1e-6
    found = graded_score(
        API, [make_result("R1", Verdict.PASS, m, 1.0, s)], stratum, weights, vote=CENTRE
    )
    up = graded_score(
        API, [make_result("R1", Verdict.PASS, m + h, 1.0, s)], stratum, weights, vote=CENTRE
    ).score
    down = graded_score(
        API, [make_result("R1", Verdict.PASS, m - h, 1.0, s)], stratum, weights, vote=CENTRE
    ).score
    assert up is not None and down is not None and found.sigma is not None
    assert found.sigma == pytest.approx(abs(up - down) / (2 * h) * s, rel=1e-5)


def test_an_unmeasured_error_does_not_grade(make_result: Result) -> None:
    check = _ordering(check_calibration(tau=1.0, factor=None), 0.5)
    stratum = Stratum(model=stratum_model({"R1": check}), source="test", artifact=None)
    found = graded_score(
        API, [make_result("R1", Verdict.PASS, 0.2, 1.0, 0.1)], stratum, {"R1": 1.0}, vote=CENTRE
    )
    assert (found.abstained, found.reason) == (True, NO_GRADED)


def test_the_graded_scorer_opens_the_calibrated_gate(
    settings: Settings, make_result: Result
) -> None:
    fields = {"profile": settings.profile, "checks_hash": active_checks_hash(settings)}
    write_artifact(default_artifact_path(settings), **fields)
    scorer = GradedScorer(settings, checks())
    assert scorer.unavailable() is None
    assert scorer.thresholds().startswith("calibrated:")
    found = scorer.score([make_result("R1", Verdict.PASS, 0.1, 1.0, 0.01)])
    assert found.reason == NO_GRADED
    assert (GradedScorer.name, GradedScorer.version, GradedScorer.calibrated) == (
        "graded",
        "1",
        True,
    )


def test_no_check_that_orders_severity_abstains(make_result: Result) -> None:
    stratum = _stratum(R1=-0.1, R2=None)
    weights = stratum_weights(stratum, monotonicity_weight)
    assert set(weights.values()) == {0.0}
    found = graded_score(
        API, [make_result("R1", Verdict.FAIL, 5.0, 1.0, 0.1)], stratum, weights, vote=CENTRE
    )
    assert (found.score, found.abstained, found.reason) == (None, True, NO_GRADED)


def test_the_graded_scorer_refuses_without_a_calibration(
    settings: Settings, make_result: Result
) -> None:
    scorer = GradedScorer(settings, checks())
    assert scorer.unavailable() is not None
    with pytest.raises(UsageError):
        scorer.score([make_result("R1", Verdict.PASS, 0.1, 1.0, 0.01)])


def _mixed(make_result: Result) -> tuple[Stratum, list[CheckResult]]:
    """Bias, sigma factors other than 1 (0 for R4_jump), intervals that cross tau, two subjects of
    R1 and a structural abstention above them."""
    calibrated = {
        "R1": _ordering(
            check_calibration(tau=1.0, a=0.3, b=2.0, scale=0.5, bias=0.05, factor=0.7), 0.6
        ),
        "R2": _ordering(check_calibration(tau=0.4, a=-0.2, b=3.0, scale=0.2, factor=1.5), 0.3),
        "R4_jump": _ordering(check_calibration(tau=2.0, b=4.0, scale=0.1, factor=0.0), 0.45),
    }
    stratum = Stratum(model=stratum_model(calibrated), source="test", artifact=None)
    results = [
        make_result("R1", Verdict.PASS, 0.6, 1.0, 0.1),
        _crossing(make_result, "R1", 0.95, 0.2),
        make_result("R2", Verdict.FAIL, 0.5, 1.0, 0.05),
        make_result("R1", Verdict.ABSTAIN, 3.0, 1.0, 0.1),
        make_result("R4_jump", Verdict.PASS, 1.7, 1.0, 0.3),
    ]
    return stratum, results


def _mixed_score(make_result: Result, vote: VoteAt) -> AggregateScore:
    stratum, results = _mixed(make_result)
    weights = stratum_weights(stratum, monotonicity_weight)
    return graded_score(API, results, stratum, weights, vote=vote)


def test_the_centre_vote_scores_to_the_last_bit_as_before(make_result: Result) -> None:
    found = _mixed_score(make_result, CENTRE)
    assert found.score is not None and found.sigma is not None
    bits = {c: p.hex() for c, p in found.per_check.items()}
    assert {"score": found.score.hex(), "sigma": found.sigma.hex(), **bits} == CENTRE_BITS
    assert (found.n_decided, found.n_failed, found.coverage) == (3, 1, 1.0)


@pytest.mark.parametrize("profile", ["fast", "precise"])
def test_the_second_run_votes_guaranteed_and_the_default_at_the_centre(
    make_settings: SettingsFactory, profile: str
) -> None:
    """The committed configuration is the second run's; the default and the first run's control
    reading vote at the centre."""
    settings = make_settings(profile=profile)
    assert graded_score_settings(settings).vote == GUARANTEED
    assert GradedScoreSettings().vote == CENTRE
    control = load_vlm_comparison(settings).v3
    assert control is not None and control.vote == CENTRE


def test_a_guaranteed_vote_reads_p_at_the_lower_end_of_the_interval(make_result: Result) -> None:
    check = _ordering(check_calibration(tau=1.0, b=2.0, scale=1.0, bias=0.05, factor=0.7), 0.5)
    stratum = Stratum(model=stratum_model({"R1": check}), source="test", artifact=None)
    m, s = 1.15, 0.2  # m - bias = 1.1 and k factor sigma = 0.28: [0.82, 1.38] crosses tau = 1
    results = [_crossing(make_result, "R1", m, s)]
    centre = graded_score(API, results, stratum, {"R1": 1.0}, vote=CENTRE)
    end = graded_score(API, results, stratum, {"R1": 1.0}, vote=GUARANTEED)
    at_low = API.violation_probability(check, m - K_SIGMA * 0.7 * s)
    at_tau = API.violation_probability(check, 1.0 + 0.05)
    assert at_low is not None and at_tau is not None
    assert end.per_check["R1"] == pytest.approx(at_low, rel=1e-12)
    assert end.per_check["R1"] < at_tau < centre.per_check["R1"]
    assert end.score is not None and centre.score is not None and end.score > centre.score
    assert (end.decided, end.n_failed) == (centre.decided, centre.n_failed) == ({"R1"}, 1)


def test_a_guaranteed_vote_moves_only_the_checks_with_an_error(make_result: Result) -> None:
    centre = _mixed_score(make_result, CENTRE)
    end = _mixed_score(make_result, GUARANTEED)
    assert end.per_check["R4_jump"] == centre.per_check["R4_jump"]
    assert all(end.per_check[c] < centre.per_check[c] for c in ("R1", "R2"))


def test_a_vote_without_error_is_the_same_at_both_ends(make_result: Result) -> None:
    stratum = _stratum(R1=0.5)
    results = [make_result("R1", Verdict.PASS, 0.9, 1.0, 0.0)]
    centre = graded_score(API, results, stratum, {"R1": 1.0}, vote=CENTRE)
    end = graded_score(API, results, stratum, {"R1": 1.0}, vote=GUARANTEED)
    assert (end.score, end.sigma, dict(end.per_check)) == (
        centre.score,
        centre.sigma,
        dict(centre.per_check),
    )


def test_a_guaranteed_vote_is_part_of_the_scorer_stamp(make_settings: SettingsFactory) -> None:
    labels = {}
    for vote in (CENTRE, GUARANTEED):
        settings = make_settings(f"graded_score.vote={vote}", profile="precise")
        fields = {"profile": settings.profile, "checks_hash": active_checks_hash(settings)}
        write_artifact(default_artifact_path(settings), **fields)
        labels[vote] = GradedScorer(settings, checks()).thresholds()
    assert VOTE_TAG not in labels[CENTRE]
    assert labels[GUARANTEED] == f"{labels[CENTRE]}{VOTE_TAG}{GUARANTEED}"


def test_an_unknown_vote_is_a_configuration_error(make_settings: SettingsFactory) -> None:
    settings = make_settings("graded_score.vote=midpoint")
    with pytest.raises(ConfigError, match=r"\[graded_score\]"):
        graded_score_settings(settings)
    with pytest.raises(ConfigError):
        GradedScorer(settings, checks())


@pytest.mark.parametrize("vote", [CENTRE, GUARANTEED])
def test_the_graded_scorer_scores_at_its_configured_vote(
    make_settings: SettingsFactory, make_result: Result, vote: VoteAt
) -> None:
    mixed, results = _mixed(make_result)
    stratum = Stratum(model=mixed.model, source="test", artifact=None, device="cpu")
    opened = dataclasses.replace(API, open_stratum=lambda *_, **__: stratum)
    scorer = GradedScorer(make_settings(f"graded_score.vote={vote}"), checks(), lambda: opened)
    assert scorer.score(results) == _mixed_score(make_result, vote)


@pytest.mark.parametrize("k", [1.5, 3.0])
def test_a_guaranteed_vote_reads_the_k_the_stratum_was_fitted_with(
    make_result: Result, k: float
) -> None:
    mixed, results = _mixed(make_result)
    stratum = Stratum(
        model=mixed.model.model_copy(update={"k_sigma": k}), source="test", artifact=None
    )
    found = graded_score(
        API, results, stratum, stratum_weights(stratum, monotonicity_weight), vote=GUARANTEED
    )
    check = stratum.check("R1")
    assert check is not None
    at_low = API.violation_probability(check, 0.95 - k * 0.7 * 0.2)
    assert at_low is not None and found.per_check["R1"] == pytest.approx(at_low, rel=1e-12)
    assert vote_k_sigma(stratum, GUARANTEED) == stratum_k_sigma(stratum)


def test_a_guaranteed_sigma_is_the_delta_method_at_the_lower_end(make_result: Result) -> None:
    stratum, weights = _stratum(R1=0.5), {"R1": 1.0}
    m, s, h = 0.8, 0.1, 1e-6

    def at(magnitude: float) -> AggregateScore:
        result = make_result("R1", Verdict.PASS, magnitude, 1.0, s)
        return graded_score(API, [result], stratum, weights, vote=GUARANTEED)

    up, down, found = at(m + h).score, at(m - h).score, at(m)
    assert up is not None and down is not None and found.sigma is not None
    assert found.sigma == pytest.approx(abs(up - down) / (2 * h) * s, rel=1e-5)
