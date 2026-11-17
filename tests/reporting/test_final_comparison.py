"""The comparison table's values on hand-built rows: pair accuracy, its difference, B1's false
alarms and detection at u_B1, and the shape of every interval."""

from __future__ import annotations

import re

from physverify.baselines.records import ClipRow, Cuts, PartRows, SetRows
from physverify.baselines.rules import CONFIRMED, NOT_EVALUABLE, REFUTED
from physverify.baselines.settings import BootstrapSettings, Part, VlmComparisonSettings
from physverify.reporting.final_comparison import Line, p1_lines, part2_lines

CI = re.compile(r"^\[(-?\d\.\d{3}), (-?\d\.\d{3})\]$")
U_B1 = 0.5
SHA = "0" * 64


def config(max_uninterpretable: float = 0.5) -> VlmComparisonSettings:
    boot = BootstrapSettings(n=300, seed=0, ci=0.95)
    return VlmComparisonSettings(
        clean_fpr=0.1,
        max_uninterpretable=max_uninterpretable,
        real_fpr=0.1,
        real_fpr_upper=0.5,
        agreement_partition="test",
        pairs=boot,
        agreement=boot,
        judges={},
        sets={},
    )


def clip(
    clip_id: str, scene: str, perturbed: bool, b1: float | None, judge: float | None
) -> ClipRow:
    return ClipRow(clip_id=clip_id, scene=scene, perturbed=perturbed, b1=b1, judge=judge)


def part(name: Part, rows: tuple[ClipRow, ...]) -> PartRows:
    cuts = Cuts(
        u_b1=U_B1,
        clean_fpr=0.1,
        n_clean=10,
        calibration_dataset="calib",
        calibration_sha256=SHA,
        excluded_checks=(),
    )
    found = SetRows(dataset=f"{name}_set", subset=None, scores_sha256=SHA, stamps=(), rows=rows)
    return PartRows(
        part=name,
        judge="judge",
        cut=4.0,
        cuts=cuts,
        cuts_sha256=SHA,
        freeze=None,
        looks=0,
        sets=(found,),
    )


# Per scene, (B1, judge) pair outcomes: s1 (1, 0), s2 (1, tie), s3 (0, unread so tie).
KUBRIC = part(
    "kubric",
    (
        clip("s1c", "s1", False, 0.1, 2.0),
        clip("s1p", "s1", True, 0.9, 5.0),
        clip("s2c", "s2", False, 0.2, 4.0),
        clip("s2p", "s2", True, 0.8, 4.0),
        clip("s3c", "s3", False, 0.7, 3.0),
        clip("s3p", "s3", True, 0.3, None),
    ),
)
REAL = part(
    "real",
    tuple(clip(f"r{i}", f"r{i}", False, b1, 3.0) for i, b1 in enumerate((0.1, 0.9, 0.2, None))),
)


def by_id(lines: list[Line]) -> dict[str, Line]:
    return {line.id: line for line in lines}


def bounds(line: Line, value: float) -> tuple[float, float]:
    """The interval's bounds, checked to hold ``value`` (the point estimate)."""
    found = CI.match(line.ci)
    assert found, line.ci
    low, high = float(found[1]), float(found[2])
    assert low <= value <= high
    return low, high


def test_pair_accuracy_and_its_difference() -> None:
    lines = by_id(p1_lines(KUBRIC, config(), "kubric.json"))
    pa_b1, pa_judge, delta = lines["part1.pa_b1"], lines["part1.pa_judge"], lines["part1.delta"]
    assert (pa_b1.value, pa_judge.value, delta.value) == ("0.667", "0.333", "0.333")
    assert all(x.note.startswith("n 3") for x in (pa_b1, pa_judge, delta))
    assert "judge unread 0.167 (limit 0.5)" in delta.note
    for line in (pa_b1, pa_judge):
        low, high = bounds(line, float(line.value))
        assert low >= 0.0 and high <= 1.0
    low, high = bounds(delta, 1 / 3)
    assert low >= -0.5 and high <= 1.0
    assert delta.verdict == (CONFIRMED if low > 0 else REFUTED)


def test_a_judge_that_reads_too_few_clips_leaves_the_difference_unjudged() -> None:
    delta = by_id(p1_lines(KUBRIC, config(max_uninterpretable=0.1), ""))["part1.delta"]
    assert delta.value == "0.333" and delta.verdict == NOT_EVALUABLE


def test_false_alarms_and_detection_at_u_b1() -> None:
    lines = by_id(part2_lines(KUBRIC, REAL, config(), "kubric.json", "real.json"))
    fpr = lines["part2.fpr.real_set"]
    assert fpr.value == "0.333 (1/3)" and fpr.note == "Clopper-Pearson"
    assert bounds(fpr, 1 / 3)[0] >= 0.0
    detection = lines["part2.detection"]
    assert detection.value == "0.333" and detection.note == "n 6"
    low, high = bounds(detection, 1 / 3)
    assert low >= -1.0 and high <= 1.0
    assert lines["part2"].value == f"u_B1 {U_B1:.3f}"
