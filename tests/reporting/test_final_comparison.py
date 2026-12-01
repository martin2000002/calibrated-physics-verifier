"""The comparison table's values on hand-built rows: pair accuracy, its difference, B1's false
alarms and detection at u_B1, and the shape of every interval."""

from __future__ import annotations

import re
from pathlib import Path

from comparison_cases import KUBRIC, REAL, U_B1, config

from physverify.baselines.records import NullSet, PartRows
from physverify.baselines.rules import CONFIRMED, NOT_EVALUABLE, REFUTED
from physverify.baselines.settings import POOLED, REAL_CLEAN, STRICTEST, NullCombine
from physverify.reporting.comparison_lines import Line
from physverify.reporting.final_comparison import ComparisonInputs, comparison_lines, p1_lines
from physverify.reporting.final_part2 import B1_NOTE, part2_lines

CI = re.compile(r"^\[(-?\d\.\d{3}), (-?\d\.\d{3})\]$")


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


def real_null(part: PartRows, combine: NullCombine = POOLED) -> PartRows:
    sets = tuple(
        NullSet(dataset=d, subset="full", clips=5, n=5, cut=U_B1, flagged=0)
        for d in ("physics_iq", "pisa")
    )
    update = {"null_source": REAL_CLEAN, "null_sets": sets, "null_combine": combine}
    return part.model_copy(update={"cuts": part.cuts.model_copy(update=update)})


def test_the_cut_note_names_the_null_it_was_set_on() -> None:
    calib = by_id(part2_lines(KUBRIC, REAL, config(), "", ""))["part2"]
    assert calib.note == B1_NOTE
    real = by_id(part2_lines(real_null(KUBRIC), real_null(REAL), config(), "", ""))["part2"]
    assert real.value == calib.value and real.verdict == calib.verdict
    assert real.note.endswith(
        "u_B1 is the quantile of B1 over every clip of the real development sets physics_iq, "
        "pisa pooled (in-sample on those sets)"
    )
    parts = (real_null(KUBRIC, STRICTEST), real_null(REAL, STRICTEST))
    strictest = by_id(part2_lines(*parts, config(), "", ""))["part2"]
    assert strictest.note.endswith(
        "u_B1 is the largest of the per-set quantiles of B1 on the real development sets "
        "physics_iq, pisa (in-sample on those sets)"
    )


def test_parts_cut_on_different_nulls_leave_part2_unjudged() -> None:
    for kubric, real in (
        (KUBRIC, real_null(REAL)),
        (real_null(KUBRIC, STRICTEST), real_null(REAL)),
    ):
        lines = by_id(part2_lines(kubric, real, config(), "", ""))
        assert lines["part2"].verdict == NOT_EVALUABLE and lines["part2"].value == "n/a"


def test_the_table_reads_parts_written_before_and_with_the_null_keys(tmp_path: Path) -> None:
    found = {}
    for label, parts in (
        ("before", (KUBRIC, REAL)),
        ("real", (real_null(KUBRIC), real_null(REAL))),
    ):
        paths = [tmp_path / f"{label}_{p.part}.json" for p in parts]
        for path, part in zip(paths, parts, strict=True):
            path.write_text(part.to_json(), encoding="utf-8")
        lines = comparison_lines(ComparisonInputs(kubric=paths[0], real=paths[1]), config())
        found[label] = by_id(lines)
    assert "null_source" not in (tmp_path / "before_kubric.json").read_text(encoding="utf-8")
    assert found["before"]["part2"].value == found["real"]["part2"].value == f"u_B1 {U_B1:.3f}"
    before, real = (found[k]["part2.fpr.real_set"] for k in ("before", "real"))
    assert (before.value, before.ci) == (real.value, real.ci)
