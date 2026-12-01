"""B1 = 1 - S graded, read at the ``[graded_score]`` vote the application configures."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CALIBRATION_TESTS = str(Path(__file__).resolve().parent.parent / "calibration")
if CALIBRATION_TESTS not in sys.path:
    sys.path.insert(0, CALIBRATION_TESTS)

from settings_factory import SettingsFactory  # noqa: E402
from stratum_cases import check_calibration, stratum_model  # noqa: E402
from wiring import checks  # noqa: E402

from physverify.app.services import verifier_b1  # noqa: E402
from physverify.baselines.verifier_values import B1  # noqa: E402
from physverify.calibration.api import calibration_api  # noqa: E402
from physverify.calibration.artifact_io import Stratum  # noqa: E402
from physverify.finetune.scorers.graded import (  # noqa: E402
    CENTRE,
    GUARANTEED,
    VoteAt,
    graded_score,
    monotonicity_weight,
    stratum_weights,
)
from physverify.schema.checks import AbstainReason, CheckResult, InputLevel, Verdict  # noqa: E402
from physverify.stats.intervals import Ci  # noqa: E402

API = calibration_api()


def _stratum() -> Stratum:
    check = check_calibration(tau=1.0, b=2.0, scale=1.0, bias=0.05, factor=0.7)
    mono = check.monotonicity.model_copy(update={"ci": Ci(low=0.5, high=0.7)})
    calibrated = {"R1": check.model_copy(update={"monotonicity": mono})}
    return Stratum(model=stratum_model(calibrated), source="test", artifact=None)


def _crossing() -> list[CheckResult]:
    return [
        CheckResult(
            check_id="R1",
            clip_id="clip",
            subject=("o0",),
            frame_span=None,
            magnitude=1.15,
            sigma=0.2,
            unit="",
            verdict=Verdict.ABSTAIN,
            input_level=InputLevel.PERCEIVED,
            threshold=1.0,
            abstain_reason=AbstainReason.INTERVAL_CROSSES_THRESHOLD,
        )
    ]


@pytest.mark.parametrize("vote", [CENTRE, GUARANTEED])
def test_b1_is_one_minus_the_graded_score_at_its_vote(vote: VoteAt) -> None:
    stratum, results = _stratum(), _crossing()
    weights = stratum_weights(stratum, monotonicity_weight)
    score = graded_score(API, results, stratum, weights, frozenset({"R1"}), vote=vote).score
    assert score is not None
    assert B1(API, frozenset(), vote).under(stratum)(results) == 1.0 - score


def test_the_application_builds_b1_with_the_configured_vote(
    make_settings: SettingsFactory,
) -> None:
    stratum, results = _stratum(), _crossing()
    found = {}
    for vote in (CENTRE, GUARANTEED):
        context = SimpleNamespace(
            settings=make_settings(f"graded_score.vote={vote}"), registry=lambda _: checks()
        )
        found[vote] = verifier_b1(context).under(stratum)(results)
        assert found[vote] == B1(API, frozenset(), vote).under(stratum)(results)
    assert found[GUARANTEED] < found[CENTRE]
