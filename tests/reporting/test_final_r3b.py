"""The clause row of R3b read from the R3b extension: the other eight checks stay the counted
set's, the extension's scenes and clean clips are printed beside the counted set's R3b, and a
missing extension leaves the clause rows not evaluable. The default reads every check as before."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import pytest
from cli_runner import CliRunner
from figure_cases import evaluation, heldout, share

from physverify.app.final_table import TABLE_JSON
from physverify.calibration.artifact import (
    EvaluationReport,
    EvaluationStratum,
    HeldoutMonotonicityCheck,
    Monotonicity,
    Weight,
)
from physverify.reporting import final_clause, final_table
from physverify.reporting.final_r3b import EXTENSION, MAIN, R3bExtension, r3b_extension
from physverify.reporting.final_rows import DESCRIPTIVE, FAIL, NOT_EVALUABLE, PASS, Criteria
from physverify.schema.checks import InputLevel
from physverify.stats.intervals import Ci

CHECKS = ("R1", "R2", "R3a", "R3b", "R4_jump", "R4_missing", "R4_size", "R5a", "R5b")


def clause_check(check_id: str, meets: bool, scenes: int, clean: int) -> HeldoutMonotonicityCheck:
    ci = Ci(low=0.1, high=0.9)
    return HeldoutMonotonicityCheck(
        check_id=check_id,
        monotonicity=Monotonicity(
            kendall_tau_b=0.5,
            ci=ci,
            n_pairs=10,
            n_scenes=scenes,
            median_delta_by_level={},
            monotone_medians=True,
            h1_pass=meets,
        ),
        j=Weight(value=0.5, informedness=0.5, informedness_ci=ci, n_positive=6, n_negative=clean),
        meets_h1=meets,
        meets_j=meets,
        meets_both=meets,
        meets_clause=meets,
    )


def report(failing: Collection[str], scenes: int = 15, clean: int = 15) -> EvaluationReport:
    def level(found: InputLevel) -> EvaluationStratum:
        return EvaluationStratum(
            level=found,
            profile="default",
            checks=tuple(heldout(c, share(0, 10), ()) for c in CHECKS),
            scene_kendall=(),
            real=(),
            real_clip_flags=(),
            heldout_h1=tuple(clause_check(c, c not in failing, scenes, clean) for c in CHECKS),
        )

    return evaluation(level(InputLevel.ORACLE), level(InputLevel.PERCEIVED))


MAIN_SET = report({"R3b"})
EXTENSION_SET = report({"R1", "R2"}, scenes=3, clean=3)
ATTRIBUTION = ({"checks": [{"check_id": "R1", "n_clips": 2}]}, "a.json")


def rows(extension: R3bExtension | None) -> dict[str, final_table.Row]:
    found = final_clause.clause_rows(MAIN_SET, ATTRIBUTION, Criteria(), "k.json", extension)
    return {row.id: row for row in found}


def test_the_default_reads_r3b_from_the_counted_set() -> None:
    found = rows(None)
    assert (found["R1.oracle"].value, found["R1.oracle"].status) == ("8/9", FAIL)
    assert not [key for key in found if key.startswith("R1.r3b")]
    assert found["R1.attribution"].note == "missing: R3b"


def test_the_extension_gives_r3b_and_only_r3b() -> None:
    found = rows(R3bExtension(EXTENSION_SET, "r3b.json"))
    assert (found["R1.oracle"].value, found["R1.oracle"].status) == ("9/9", PASS)
    assert "R1, R2" in found["R1.oracle"].note and "R3b" in found["R1.oracle"].note
    assert found["R1.attribution"].note == "missing: none"
    for level in ("oracle", "perceived"):
        ext, main = found[f"R1.r3b.{level}"], found[f"R1.r3b.{level}.main"]
        assert (ext.value, ext.status, ext.source) == ("meets", DESCRIPTIVE, "r3b.json")
        assert ext.note == "3 scenes for tau_b, 3 clean and 6 perturbed clips for J"
        assert (main.value, main.status, main.source) == ("does not meet", DESCRIPTIVE, "k.json")
        assert main.note.startswith("15 scenes for tau_b, 15 clean")


def test_a_missing_extension_leaves_the_clause_rows_not_evaluable(tmp_path: Path) -> None:
    assert r3b_extension(MAIN, tmp_path / "r3b.json") is None
    absent = r3b_extension(EXTENSION, tmp_path / "r3b.json")
    assert absent == R3bExtension(None, "")
    found = rows(absent)
    assert all(found[f"R1.{k}"].status == NOT_EVALUABLE for k in ("oracle", "perceived_min"))
    assert found["R1.r3b.oracle"].status == NOT_EVALUABLE
    assert found["R1.r3b.oracle.main"].value == "does not meet"


@pytest.mark.parametrize("r3b_row", [MAIN, EXTENSION])
def test_final_table_build_reads_r3b_where_its_config_says(
    cli: CliRunner, tmp_path: Path, r3b_row: str
) -> None:
    """``[final_table] r3b_row`` reaches the CLI's table: ``--r3b`` counts in R1 only with
    ``"extension"``."""
    kubric, extension = tmp_path / "kubric.json", tmp_path / "r3b.json"
    kubric.write_text(MAIN_SET.to_json(), encoding="utf-8")
    extension.write_text(EXTENSION_SET.to_json(), encoding="utf-8")
    out = tmp_path / "table"
    result = cli(
        "--set", f"final_table.r3b_row={r3b_row}",
        "final-table", "build", "--out", str(out), "--kubric", str(kubric),
        "--r3b", str(extension), "--dry-run",
    )  # fmt: skip
    assert result.code == 0, result.err
    table = json.loads((out / TABLE_JSON).read_text(encoding="utf-8"))
    found = {row["id"]: row for row in table["rows"]}
    r3b = {key: row["source"] for key, row in found.items() if key.startswith("R1.r3b.")}
    if r3b_row == EXTENSION:
        assert found["R1.oracle"]["value"] == "9/9"
        assert r3b["R1.r3b.oracle"] == r3b["R1.r3b.perceived"] == str(extension)
        assert r3b["R1.r3b.oracle.main"] == str(kubric)
    else:
        assert found["R1.oracle"]["value"] == "8/9" and not r3b


def test_final_table_build_takes_the_second_run_options(cli: CliRunner, tmp_path: Path) -> None:
    """``--no-agreement`` and ``--attribution-r3b`` reach the table: R0.one_command does not miss
    the agreement items and R1.attribution reads R3b from the extension's attribution."""
    kubric, extension = tmp_path / "kubric.json", tmp_path / "r3b.json"
    kubric.write_text(MAIN_SET.to_json(), encoding="utf-8")
    extension.write_text(EXTENSION_SET.to_json(), encoding="utf-8")
    counted, beside = tmp_path / "attribution.json", tmp_path / "attribution_r3b.json"
    counted.write_text(json.dumps({"checks": []}), encoding="utf-8")
    beside.write_text(json.dumps({"checks": []}), encoding="utf-8")
    out = tmp_path / "table"
    result = cli(
        "--set", f"final_table.r3b_row={EXTENSION}",
        "final-table", "build", "--out", str(out), "--kubric", str(kubric),
        "--r3b", str(extension), "--attribution", str(counted),
        "--attribution-r3b", str(beside), "--no-agreement", "--dry-run",
    )  # fmt: skip
    assert result.code == 0, result.err
    table = json.loads((out / TABLE_JSON).read_text(encoding="utf-8"))
    found = {row["id"]: row for row in table["rows"]}
    assert found["R0.one_command"]["note"] == (
        "freeze skipped (dry run); agreement_items: no agreement stage in this run;"
        " missing: curve, preflight"
    )
    assert found["R1.attribution"]["source"] == f"{counted}; {beside}"
