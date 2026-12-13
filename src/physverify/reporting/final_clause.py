"""The R1 clause rows of the final table: checks meeting the stratified clause, the aggregate
AUROCs and the substitution attribution of every failing check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from physverify.calibration.artifact import Auroc, EvaluationReport, EvaluationStratum
from physverify.reporting import final_r3b as r3b
from physverify.reporting.final_rows import (
    DESCRIPTIVE,
    FAIL,
    PASS,
    Criteria,
    Row,
    Status,
    ci_text,
    fmt,
    missing,
    stratum_at,
)

Loaded = tuple[Any, str]
"""A JSON document and the path it was read from (``_json_at``)."""


def _met_row(
    id_: str, criterion: str, stratum: EvaluationStratum, need: int, src: str, met: Sequence[str]
) -> Row:
    status = PASS if len(met) >= need else FAIL
    note = "meets: " + (", ".join(met) or "none")
    total = len(stratum.checks)
    return Row(id_, criterion, f"{len(met)}/{total}", "", f">= {need}/{total}", status, src, note)


def clause_rows(
    report: EvaluationReport | None,
    attribution: Loaded | None,
    c: Criteria,
    src: str,
    extension: r3b.R3bExtension | None = None,
    attribution_r3b: Loaded | None = None,
) -> list[Row]:
    """``extension``: R3b's row from the R3b extension (``final_r3b``); None: from ``report``.
    ``attribution_r3b``: the extension's attribution, R3b's when ``extension`` is given."""
    names = (
        ("R1.oracle", "oracle: checks meeting the stratified clause", f">= {c.oracle_met}/9"),
        (
            "R1.perceived_goal",
            "perceived: checks meeting the clause (goal)",
            f">= {c.perceived_goal}/9",
        ),
        (
            "R1.perceived_min",
            "perceived: checks meeting the clause (minimum)",
            f">= {c.perceived_minimum}/9",
        ),
    )
    rows: list[Row] = []
    for (id_, text, threshold), level, need in zip(
        names,
        ("oracle", "perceived", "perceived"),
        (c.oracle_met, c.perceived_goal, c.perceived_minimum),
        strict=True,
    ):
        stratum = None if report is None else stratum_at(report, level)
        beside = None if extension is None else extension.stratum(level)
        if stratum is None or (extension is not None and beside is None):
            rows.append(missing(id_, text, threshold, f"{level} evaluation"))
        else:
            rows.append(_met_row(id_, text, stratum, need, src, r3b.met_checks(stratum, beside)))
    perceived = None if report is None else stratum_at(report, "perceived")
    rows.append(auroc_row(perceived, c, src))
    rows.append(auroc_s_row(perceived, src))
    beside = None if extension is None else extension.stratum("perceived")
    rows.append(_attribution_row(perceived, attribution, beside, attribution_r3b))
    return rows if extension is None else [*rows, *r3b.r3b_rows(report, extension, src)]


def auroc_row(perceived: EvaluationStratum | None, c: Criteria, src: str) -> Row:
    """The aggregate AUROC of the verifier's graded score B1 (the score the hypothesis judges)."""
    text, threshold = "perceived: aggregate AUROC of B1", f">= {c.perceived_auroc}"
    found = None if perceived is None else perceived.auroc_graded
    if found is None or found.value is None:
        return missing("R1.perceived_auroc", text, threshold, "held-out aggregate AUROC of B1")
    status = PASS if found.value >= c.perceived_auroc else FAIL
    return _auroc_line("R1.perceived_auroc", text, found, threshold, status, src)


def auroc_s_row(perceived: EvaluationStratum | None, src: str) -> Row:
    """The same AUROC of the calibrated score 1 - S, printed beside it but judged by no rule."""
    text = "perceived: aggregate AUROC of 1 - S (descriptive)"
    found = None if perceived is None else perceived.auroc
    if found is None or found.value is None:
        return missing("R1.perceived_auroc_s", text, "", "held-out aggregate AUROC of 1 - S")
    return _auroc_line("R1.perceived_auroc_s", text, found, "", DESCRIPTIVE, src)


def _auroc_line(id_: str, text: str, found: Auroc, threshold: str, status: Status, src: str) -> Row:
    return Row(
        id_,
        text,
        fmt(found.value),
        ci_text(found.ci.low, found.ci.high),
        threshold,
        status,
        src,
        f"{found.n_positive} perturbed, {found.n_negative} clean clips",
    )


def _attributed(attribution: Loaded | None) -> set[str]:
    """The checks an attribution report attributed over at least one clip."""
    if attribution is None:
        return set()
    return {c["check_id"] for c in attribution[0].get("checks", ()) if c.get("n_clips", 0) > 0}


def _attribution_row(
    perceived: EvaluationStratum | None,
    attribution: Loaded | None,
    extension: EvaluationStratum | None = None,
    attribution_r3b: Loaded | None = None,
) -> Row:
    """With ``extension``, R3b's clause is the extension's, so its attribution is read from
    ``attribution_r3b`` (the extension's) instead of the counted set's ``attribution``."""
    text = "every check failing the clause has a substitution attribution"
    if perceived is None or attribution is None:
        return missing("R1.attribution", text, "all failing checks", "attribution or stratum")
    met = set(r3b.met_checks(perceived, extension))
    failing = sorted({c.check_id for c in perceived.checks} - met)
    attributed = _attributed(attribution)
    sources = [attribution[1]]
    if extension is not None:
        attributed = (attributed - {r3b.R3B}) | ({r3b.R3B} & _attributed(attribution_r3b))
        sources += [] if attribution_r3b is None else [attribution_r3b[1]]
    covered = [check for check in failing if check in attributed]
    status = PASS if len(covered) == len(failing) else FAIL
    absent = sorted(set(failing) - set(covered))
    note = "missing: " + (", ".join(absent) or "none")
    if extension is not None and attribution_r3b is None and r3b.R3B in absent:
        note += " (no attribution of the R3b extension)"
    return Row(
        "R1.attribution",
        text,
        f"{len(covered)}/{len(failing)}",
        "",
        "all failing checks",
        status,
        "; ".join(sources),
        note,
    )
