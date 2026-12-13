"""The rule 1.1 reading and the B1 weight of every check under each stratum of a dev-score's
full calib fit, for its log, so what an extension changes there shows before any freeze. Rule 1.1
is read on every stratum, although the decision record only reads it on the consumed one. A B1
weight is the check's normalised weight before ``[check_scope]`` leaves any check out."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from physverify.app.context import AppContext
from physverify.app.services import checks_hash_for
from physverify.calibration.artifact_io import CalibrationError, load_calibration
from physverify.calibration.exclusions.decision import r5a_decisions
from physverify.calibration.exclusions.inputs import ConsumedStratum, consumed_stratum
from physverify.calibration.exclusions.rules import SECTION, ExclusionRules, exclusion_rules
from physverify.calibration.settings import calibration_settings
from physverify.checks._base import CHECKS
from physverify.config.plugin_context import registry_of
from physverify.core.errors import ConfigError
from physverify.core.markdown import SIG4
from physverify.finetune.scorers.graded import monotonicity_weight, stratum_weights
from physverify.schema.checks import InputLevel
from physverify.verification.exclusion_record import ExclusionInputError, RuleEvidence


def rule_lines(context: AppContext, artifact: Path) -> list[str]:
    """One header per stratum (``<level>/<profile>: ...``) and one line per check."""
    checks_hash = checks_hash_for(context)
    try:
        known = registry_of(context, CHECKS)
        rules = exclusion_rules(context.settings.sections.get(SECTION, {}), known)
        calibration = load_calibration(artifact, checks_hash=checks_hash)
    except (ConfigError, CalibrationError) as exc:
        return [f"note: no rule 1.1 / B1 reading of {artifact}: {exc}"]
    gated = calibration_settings(context.settings).require_calibrated_artifact
    lines: list[str] = []
    for level, profile in calibration.strata():
        at = rules.model_copy(update={"consumed_level": level, "consumed_profile": profile})
        try:
            consumed = consumed_stratum(
                artifact, calibration, at, checks_hash=checks_hash, require_calibrated=gated
            )
        except ExclusionInputError as exc:
            lines.append(f"{level.value}/{profile}: no rule 1.1 / B1 reading ({exc})")
            continue
        lines += _stratum_lines(consumed, rules, level, profile)
    return lines


def _stratum_lines(
    consumed: ConsumedStratum, rules: ExclusionRules, level: InputLevel, profile: str
) -> list[str]:
    stratum = consumed.stratum
    decisions = {e.check_id: e for e in r5a_decisions(consumed, rules.r5a)}
    weights = stratum_weights(stratum, monotonicity_weight)
    raw = {c: monotonicity_weight(check) for c, check in stratum.model.checks.items()}
    top = max(weights, key=lambda c: (raw[c], c), default=None)
    kept = sorted(c for c, e in decisions.items() if not e.excluded)
    consumed_mark = (
        " (the stratum the exclusion rules consume)"
        if (level, profile) == (rules.consumed_level, rules.consumed_profile)
        else ""
    )
    unusable = "" if consumed.problem is None else f" (stratum unusable: {consumed.problem})"
    header = (
        f"{level.value}/{profile}: rule 1.1 keeps {len(kept)}/{len(decisions)} "
        f"({','.join(kept) or 'none'}){unusable}; B1 top {top or '-'} (monotonicity weight "
        f"{SIG4(None if top is None else raw[top])}){consumed_mark}"
    )
    checks = sorted(set(decisions) | set(stratum.model.checks))
    return [header, *(_check_line(consumed, decisions, weights, raw, c) for c in checks)]


def _check_line(
    consumed: ConsumedStratum,
    decisions: Mapping[str, RuleEvidence],
    weights: Mapping[str, float],
    raw: Mapping[str, float],
    check_id: str,
) -> str:
    no_tau = "" if check_id in weights else " (no tau)"
    return (
        f"  {check_id} rule 1.1 {_decision(decisions.get(check_id))}; weight "
        f"{SIG4(consumed.stratum.weight(check_id))}; tau_b low "
        f"{SIG4(_tau_b_low(consumed, check_id))}; B1 weight {SIG4(weights.get(check_id, 0.0))}"
        f"{no_tau} (monotonicity weight {SIG4(raw.get(check_id))})"
    )


def _decision(evidence: RuleEvidence | None) -> str:
    if evidence is None:
        return "not read"
    return f"excluded ({evidence.reason})" if evidence.excluded else "kept"


def _tau_b_low(consumed: ConsumedStratum, check_id: str) -> float | None:
    check = consumed.stratum.check(check_id)
    return None if check is None else check.monotonicity.ci.low
