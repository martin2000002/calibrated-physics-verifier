"""Part 2 of the comparison table with the first run's configuration beside the configured one: per
set FPR and detection with its two legs for both readings, the in-sample sets the verdict leaves
out, the required sets, the reading rule's note, and files written before the control column."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from comparison_cases import SHA, U_B1, clip, config

from physverify.baselines.records import ClipRow, Cuts, NullSet, PartRows, SetRows
from physverify.baselines.rules import CONFIRMED, NOT_EVALUABLE, REFUTED
from physverify.baselines.settings import REAL_CLEAN, STRICTEST
from physverify.reporting.comparison_lines import DESCRIPTIVE, Line
from physverify.reporting.final_comparison import ComparisonInputs, comparison_lines
from physverify.reporting.final_control import control_lines
from physverify.reporting.final_part2 import IN_SAMPLE_NOTE, part2_lines

SCENES = 10
REAL_CLIPS = 20


def by_id(lines: list[Line]) -> dict[str, Line]:
    return {line.id: line for line in lines}


def cuts(u_b1: float = U_B1, **extra: object) -> Cuts:
    return Cuts(
        u_b1=u_b1,
        clean_fpr=0.1,
        n_clean=10,
        calibration_dataset="calib",
        calibration_sha256=SHA,
        excluded_checks=(),
        **extra,  # type: ignore[arg-type]
    )


V3 = cuts(vote="centre")
WITH_V3 = cuts(vote="guaranteed", v3=V3)


def part(name: str, sets: tuple[SetRows, ...], found: Cuts = WITH_V3) -> PartRows:
    return PartRows(
        part=name,  # type: ignore[arg-type]
        judge="judge",
        cut=4.0,
        cuts=found,
        cuts_sha256=SHA,
        freeze=None,
        looks=0,
        sets=sets,
    )


def set_rows(dataset: str, rows: tuple[ClipRow, ...]) -> SetRows:
    return SetRows(dataset=dataset, subset=None, scores_sha256=SHA, stamps=(), rows=rows)


def with_v3(row: ClipRow, b1_v3: float) -> ClipRow:
    return row.model_copy(update={"b1_v3": b1_v3})


def kubric(v3_perturbed: float = 0.9) -> PartRows:
    """Every scene's perturbed clip above u_B1 and its clean one below, for both readings."""
    rows = tuple(
        with_v3(clip(f"s{i}{kind}", f"s{i}", kind == "p", b1, 3.0), v3)
        for i in range(SCENES)
        for kind, b1, v3 in (("c", 0.1, 0.2), ("p", 0.9, v3_perturbed))
    )
    return part("kubric", (set_rows("kubric_set", rows),))


def real_set(dataset: str, loud_v3: int = 0) -> SetRows:
    """Twenty quiet clean clips under B1; ``loud_v3`` of them above u_B1 under B1 (v3)."""
    rows = tuple(
        with_v3(
            clip(f"{dataset}{i}", f"{dataset}{i}", False, 0.1, 3.0), 0.9 if i < loud_v3 else 0.1
        )
        for i in range(REAL_CLIPS)
    )
    return set_rows(dataset, rows)


def real(*sets: SetRows, found: Cuts = WITH_V3) -> PartRows:
    return part("real", sets, found)


def test_both_readings_print_their_fpr_and_both_legs_of_detection() -> None:
    lines = by_id(part2_lines(kubric(), real(real_set("own", 2)), config(), "k.json", "r.json"))
    assert lines["part2.fpr.own"].value == "0.000 (0/20)"
    assert lines["part2.fpr.own.v3"].value == "0.100 (2/20)"
    for suffix in ("", ".v3"):
        assert lines[f"part2.detection{suffix}"].value == "1.000"
        assert lines[f"part2.detection.tpr{suffix}"].value == "1.000 (10/10)"
        assert lines[f"part2.detection.fpr{suffix}"].value == "0.000 (0/10)"
        assert lines[f"part2.detection.tpr{suffix}"].note == "Clopper-Pearson"
    assert all(line.verdict == DESCRIPTIVE for key, line in lines.items() if key != "part2")
    assert lines["part2.v3"].value == lines["part2"].value == "u_B1 0.500"


def test_a_pass_of_both_readings_is_not_credited_to_the_changes() -> None:
    lines = by_id(part2_lines(kubric(), real(real_set("own", 2)), config(), "", ""))
    assert lines["part2"].verdict == CONFIRMED
    assert lines["part2.v3"].note.startswith("the same rule gives confirmed")
    assert "passes too (part2.v3): the pass is not credited" in lines["part2"].note


def test_a_control_that_fails_is_named_and_never_judged() -> None:
    lines = by_id(part2_lines(kubric(), real(real_set("own", 5)), config(), "", ""))
    assert lines["part2"].verdict == CONFIRMED and lines["part2.v3"].verdict == DESCRIPTIVE
    assert lines["part2"].note.endswith("the first run's configuration: refuted (part2.v3)")
    weak = by_id(part2_lines(kubric(0.1), real(real_set("own")), config(), "", ""))
    assert weak["part2.detection.tpr.v3"].value == "0.000 (0/10)"
    assert "not_evaluable" in weak["part2.v3"].note or "refuted" in weak["part2.v3"].note


def test_a_set_the_null_was_set_on_is_in_sample_and_not_judged() -> None:
    null = (NullSet(dataset="dev", subset=None, clips=20, n=20, cut=U_B1, flagged=0),)
    found = cuts(vote="centre", null_source=REAL_CLEAN, null_combine=STRICTEST, null_sets=null)
    loud = real_set("dev", 0).model_copy(
        update={"rows": tuple(r.model_copy(update={"b1": 0.9}) for r in real_set("dev").rows)}
    )
    alone = by_id(
        part2_lines(part("kubric", kubric().sets, found), real(loud, found=found), config(), "", "")
    )
    assert (
        alone["part2.fpr.dev"].note == IN_SAMPLE_NOTE
        and alone["part2.fpr.dev"].value == "1.000 (20/20)"
    )
    assert alone["part2"].verdict == NOT_EVALUABLE
    beside = by_id(
        part2_lines(
            part("kubric", kubric().sets, found),
            real(loud, real_set("own"), found=found),
            config(),
            "",
            "",
        )
    )
    assert (
        beside["part2.fpr.own"].note == "Clopper-Pearson" and beside["part2"].verdict == CONFIRMED
    )


def test_every_required_set_must_be_read() -> None:
    required = config(part2_required=("own", "fresh"))
    one = by_id(part2_lines(kubric(), real(real_set("own")), required, "", ""))
    assert one["part2"].verdict == NOT_EVALUABLE and "own, fresh (required)" in one["part2"].rule
    both = by_id(part2_lines(kubric(), real(real_set("own"), real_set("fresh")), required, "", ""))
    assert both["part2"].verdict == CONFIRMED
    loud_other = real(real_set("own"), real_set("fresh"), real_set("other", 0))
    other = loud_other.model_copy(
        update={
            "sets": (
                *loud_other.sets[:2],
                set_rows(
                    "other", tuple(r.model_copy(update={"b1": 0.9}) for r in real_set("other").rows)
                ),
            )
        }
    )
    assert by_id(part2_lines(kubric(), other, required, "", ""))["part2"].verdict == CONFIRMED
    assert by_id(part2_lines(kubric(), other, config(), "", ""))["part2"].verdict == REFUTED


def test_the_control_pair_accuracy_and_paired_auroc() -> None:
    lines = by_id(control_lines(kubric(0.15), config().pairs, "k.json"))
    assert lines["part1.pa_b1.v3"].value == "0.000"
    assert lines["control.auroc_b1"].value == "1.000"
    assert lines["control.auroc_b1.v3"].value == "0.000"
    assert lines["control.auroc_b1.delta"].value == "1.000"
    assert all(line.verdict == DESCRIPTIVE for line in lines.values())
    same = by_id(control_lines(kubric(), config().pairs, ""))
    assert same["control.auroc_b1.delta"].value == "0.000"
    assert same["control.auroc_b1.delta"].ci == "[0.000, 0.000]"


def _as_before(found: PartRows) -> dict[str, Any]:
    """``found`` as written before the control column: no vote, no v3 cut, no b1_v3."""
    data: dict[str, Any] = json.loads(found.to_json())
    for key in ("vote", "v3"):
        data["cuts"].pop(key, None)
    for rows in data["sets"]:
        for row in rows["rows"]:
            row.pop("b1_v3", None)
    return data


def test_files_written_before_the_control_column_read_as_before(tmp_path: Path) -> None:
    paths = {"kubric": tmp_path / "kubric.json", "real": tmp_path / "real.json"}
    for found in (kubric(), real(real_set("own"))):
        old = _as_before(found)
        assert "v3" not in old["cuts"] and "b1_v3" not in old["sets"][0]["rows"][0]
        paths[found.part].write_text(json.dumps(old), encoding="utf-8")
        read = PartRows.model_validate(old)
        assert (read.cuts.vote, read.cuts.v3) == (None, None)
        assert {r.b1_v3 for s in read.sets for r in s.rows} == {None}
    inputs = ComparisonInputs(kubric=paths["kubric"], real=paths["real"])
    lines = by_id(comparison_lines(inputs, config()))
    assert not [key for key in lines if key.endswith(".v3") or key.startswith("control.")]
    assert lines["part2"].verdict == CONFIRMED and "first run" not in lines["part2"].note
    assert lines["part2.fpr.own"].value == "0.000 (0/20)"
