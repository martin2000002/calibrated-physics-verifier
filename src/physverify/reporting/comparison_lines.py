"""The line of the comparison table and its builders: an estimate with its interval, a rate with
its Clopper-Pearson interval, and a missing input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from physverify.baselines.records import ClipRow, PartRows
from physverify.baselines.rules import NOT_EVALUABLE, Verdict
from physverify.baselines.stats import Estimate
from physverify.reporting.final_rows import ci_text, fmt
from physverify.stats.intervals import Rate

Outcome = Verdict | Literal["descriptive"]
DESCRIPTIVE: Final[Outcome] = "descriptive"
CP_NOTE: Final = "Clopper-Pearson"


@dataclass(frozen=True)
class Line:
    id: str
    claim: str
    value: str
    ci: str
    rule: str
    verdict: Outcome
    source: str
    note: str = ""


def clip_rows(part: PartRows) -> list[ClipRow]:
    return [row for found in part.sets for row in found.rows]


def missing_line(id_: str, claim: str, rule: str) -> Line:
    return Line(id_, claim, "n/a", "", rule, NOT_EVALUABLE, "", "missing input")


def estimate_line(
    id_: str, claim: str, found: Estimate, rule: str, verdict: Outcome, src: str, note: str = ""
) -> Line:
    text = f"n {found.n}" + (f"; {note}" if note else "")
    return Line(
        id_, claim, fmt(found.value), ci_text(found.ci.low, found.ci.high), rule, verdict, src, text
    )


def rate_line(id_: str, claim: str, found: Rate, src: str, note: str = CP_NOTE) -> Line:
    value = f"{fmt(found.value)} ({found.k}/{found.n})"
    return Line(id_, claim, value, ci_text(found.ci.low, found.ci.high), "", DESCRIPTIVE, src, note)
