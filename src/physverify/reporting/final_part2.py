"""Part 2 of the comparison table: B1 at u_B1 on real video (per set FPR) and on fresh Kubric
(detection, with its two legs), for the configured reading and, under ids ending ``.v3``, for the
first run's configuration read in the same call (``Cuts.v3``, ``ClipRow.b1_v3``).

A real set u_B1 was set on (one of the cut's ``null_sets``) is in-sample, so its FPR is printed
and marked but does not enter the verdict. With ``[vlm_comparison] part2_required`` the verdict
judges those sets only, each required. The first run's configuration is judged by the same rule
and printed as descriptive. When it passes too, the note of ``part2`` says that the pass is not
credited to the second run's changes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from physverify.baselines.records import Cuts, PartRows
from physverify.baselines.rules import CONFIRMED, Verdict, part2
from physverify.baselines.settings import (
    KUBRIC_CLEAN,
    POOLED,
    STRICTEST,
    NullCombine,
    VlmComparisonSettings,
)
from physverify.baselines.stats import (
    Estimate,
    Score,
    above,
    b1_score,
    b1_v3_score,
    false_alarms,
    scene_detection,
    true_alarms,
)
from physverify.reporting.comparison_lines import (
    CP_NOTE,
    DESCRIPTIVE,
    Line,
    clip_rows,
    estimate_line,
    missing_line,
    rate_line,
)
from physverify.reporting.final_control import B1_V3, V3
from physverify.reporting.final_rows import fmt
from physverify.stats.intervals import Rate

B1_PREFIX: Final = (
    "B1 is the verifier's clip value with the scope's exclusions, not the calibrated score; "
)
B1_NOTE: Final = (
    B1_PREFIX + "u_B1 is the clean quantile of B1 on the calibration set itself (in-sample)"
)
REAL_NULL_NOTES: Final[Mapping[NullCombine, str]] = MappingProxyType(
    {
        POOLED: B1_PREFIX
        + "u_B1 is the quantile of B1 over every clip of the real development sets "
        "{sets} pooled (in-sample on those sets)",
        STRICTEST: B1_PREFIX + "u_B1 is the largest of the per-set quantiles of B1 on the real "
        "development sets {sets} (in-sample on those sets)",
    }
)
IN_SAMPLE_NOTE: Final = CP_NOTE + "; in-sample: u_B1 was set on this set, not judged"
CLAIM: Final = "B1 at u_B1: quiet on real video, detects on Kubric"
NOT_CREDITED: Final = (
    "the first run's configuration passes too ({id}): the pass is not credited to the second "
    "run's changes"
)


@dataclass(frozen=True)
class _Reading:
    """One reading of B1: its cuts and their u_B1, its per-clip value, its id suffix and its name
    in a claim."""

    cuts: Cuts
    cut: float
    score: Score
    suffix: str
    name: str


def part2_lines(
    kubric: PartRows | None,
    real: PartRows | None,
    config: VlmComparisonSettings,
    kubric_src: str,
    real_src: str,
) -> list[Line]:
    rule = _rule(config)
    cuts = agreed_cuts(kubric, real)
    if cuts is None or cuts.u_b1 is None:
        return [missing_line("part2", CLAIM, rule)]
    srcs = (kubric_src, real_src)
    lines, verdict = _reading_lines(
        _Reading(cuts, cuts.u_b1, b1_score, "", "B1"), kubric, real, config, srcs
    )
    note = b1_note(cuts)
    v3 = cuts.v3
    if v3 is not None and v3.u_b1 is not None:
        control = _Reading(v3, v3.u_b1, b1_v3_score, V3, B1_V3)
        found, control_verdict = _reading_lines(control, kubric, real, config, srcs)
        note += "; " + _credit(verdict, control_verdict)
        lines += [
            *found,
            Line(
                "part2" + V3,
                f"{CLAIM} ({B1_V3})",
                f"u_B1 {fmt(v3.u_b1)}",
                "",
                rule,
                DESCRIPTIVE,
                real_src,
                f"the same rule gives {control_verdict}; {b1_note(v3)}",
            ),
        ]
    lines.append(Line("part2", CLAIM, f"u_B1 {fmt(cuts.u_b1)}", "", rule, verdict, real_src, note))
    return lines


def agreed_cuts(kubric: PartRows | None, real: PartRows | None) -> Cuts | None:
    """The cuts of the parts read, or None when none is read or two parts disagree on u_B1, on the
    null it was set on, on the vote or on the first run's cut."""
    found = {
        (
            p.cuts.u_b1,
            p.cuts.null_source,
            p.cuts.null_combine,
            p.cuts.null_sets,
            p.cuts.vote,
            p.cuts.v3,
        ): p.cuts
        for p in (kubric, real)
        if p is not None
    }
    return next(iter(found.values())) if len(found) == 1 else None


def b1_note(cuts: Cuts) -> str:
    if cuts.null_source == KUBRIC_CLEAN:
        return B1_NOTE
    sets = ", ".join(s.dataset for s in cuts.null_sets)
    return REAL_NULL_NOTES[cuts.null_combine].format(sets=sets)


def _rule(config: VlmComparisonSettings) -> str:
    sets = (
        f"each of {', '.join(config.part2_required)} (required)"
        if config.part2_required
        else "every real set outside the null"
    )
    return (
        f"{sets}: FPR <= {config.real_fpr} and CP upper <= {config.real_fpr_upper}; "
        "fresh Kubric detection CI low > 0"
    )


def _reading_lines(
    reading: _Reading,
    kubric: PartRows | None,
    real: PartRows | None,
    config: VlmComparisonSettings,
    srcs: tuple[str, str],
) -> tuple[list[Line], Verdict]:
    """The per-set FPR and the detection lines of one reading, and its verdict."""
    flag = above(reading.cut, reading.score)
    sfx, name, ci = reading.suffix, reading.name, config.pairs.ci
    kubric_src, real_src = srcs
    fprs: dict[str, Rate] = {}
    if real is not None:
        fprs = {s.dataset: false_alarms(s.rows, flag, reading.score, ci) for s in real.sets}
    in_null = {s.dataset for s in reading.cuts.null_sets}
    lines = [
        rate_line(
            f"part2.fpr.{set_name}{sfx}",
            f"FPR of {name} > u_B1 on {set_name}",
            r,
            real_src,
            IN_SAMPLE_NOTE if set_name in in_null else CP_NOTE,
        )
        for set_name, r in fprs.items()
    ]
    detected: Estimate | None = None
    if kubric is not None:
        rows = clip_rows(kubric)
        detected = scene_detection(rows, flag, reading.score, config.pairs)
        legs = (
            ("tpr", "TPR", "perturbed", true_alarms(rows, flag, ci)),
            ("fpr", "FPR", "clean", false_alarms(rows, flag, reading.score, ci)),
        )
        lines.append(
            estimate_line(
                f"part2.detection{sfx}",
                f"TPR - FPR of {name} > u_B1 (fresh Kubric)",
                detected,
                "",
                DESCRIPTIVE,
                kubric_src,
            )
        )
        lines += [
            rate_line(
                f"part2.detection.{leg}{sfx}",
                f"{label} of {name} > u_B1, {clips} clips (fresh Kubric)",
                found,
                kubric_src,
            )
            for leg, label, clips, found in legs
        ]
    judged = {k: v for k, v in fprs.items() if k not in in_null}
    verdict = part2(
        judged, detected, config.real_fpr, config.real_fpr_upper, required=config.part2_required
    )
    return lines, verdict


def _credit(verdict: Verdict, control: Verdict) -> str:
    if verdict == control == CONFIRMED:
        return NOT_CREDITED.format(id="part2" + V3)
    return f"the first run's configuration: {control} (part2{V3})"
