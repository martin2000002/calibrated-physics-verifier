"""Where the final table reads the R3b row of the clause: from the counted Kubric set like every
other check (``[final_table] r3b_row = "main"``, the default), or from the R3b extension, the set
rendered for that check (``"extension"``). The other checks and the aggregate AUROC are the
counted set's either way. With the extension, rows ``R1.r3b.<level>`` print its R3b reading with
the scenes and clean clips it rests on, and ``R1.r3b.<level>.main`` the counted set's beside it,
both descriptive."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from physverify.calibration.artifact import EvaluationReport, EvaluationStratum
from physverify.config.models import Settings
from physverify.core.models import FrozenModel
from physverify.reporting.final_rows import (
    DESCRIPTIVE,
    Row,
    counted,
    load_evaluation,
    missing,
    stratum_at,
)

SECTION: Final = "final_table"
R3B: Final = "R3b"
LEVELS: Final = ("oracle", "perceived")
R3bRow = Literal["main", "extension"]
MAIN: Final[R3bRow] = "main"
EXTENSION: Final[R3bRow] = "extension"


class FinalTableSettings(FrozenModel):
    r3b_row: R3bRow = MAIN


def final_table_settings(settings: Settings) -> FinalTableSettings:
    return settings.section(SECTION, FinalTableSettings)


@dataclass(frozen=True)
class R3bExtension:
    """The R3b extension's evaluation (None when the run gave none) and its path."""

    report: EvaluationReport | None
    src: str

    def stratum(self, level: str) -> EvaluationStratum | None:
        return None if self.report is None else stratum_at(self.report, level)


def r3b_extension(r3b_row: R3bRow, path: Path | None) -> R3bExtension | None:
    """None at ``main``, and at ``extension`` the evaluation at ``path`` (None when absent)."""
    if r3b_row == MAIN:
        return None
    found = path if path is not None and path.is_file() else None
    return R3bExtension(None if found is None else load_evaluation(found), str(found or ""))


def met_checks(stratum: EvaluationStratum, extension: EvaluationStratum | None) -> tuple[str, ...]:
    """The checks meeting the clause, R3b's from ``extension`` when it is given."""
    met = set(counted(stratum))
    if extension is not None:
        met.discard(R3B)
        met |= {R3B} & set(counted(extension))
    return tuple(sorted(met))


def r3b_rows(report: EvaluationReport | None, extension: R3bExtension, src: str) -> list[Row]:
    rows: list[Row] = []
    for level in LEVELS:
        main = None if report is None else stratum_at(report, level)
        rows.append(
            _r3b_row(
                f"R1.r3b.{level}",
                f"R3b from the R3b extension ({level})",
                extension.stratum(level),
                extension.src,
            )
        )
        rows.append(
            _r3b_row(
                f"R1.r3b.{level}.main", f"R3b on the counted set ({level}), beside it", main, src
            )
        )
    return rows


def _r3b_row(id_: str, criterion: str, stratum: EvaluationStratum | None, src: str) -> Row:
    found = (
        None
        if stratum is None
        else next((c for c in stratum.heldout_h1 if c.check_id == R3B), None)
    )
    if found is None:
        return missing(id_, criterion, "", f"{R3B} held-out row")
    note = (
        f"{found.monotonicity.n_scenes} scenes for tau_b, {found.j.n_negative} clean and "
        f"{found.j.n_positive} perturbed clips for J"
    )
    value = "meets" if found.counted else "does not meet"
    return Row(id_, criterion, value, "", "clause", DESCRIPTIVE, src, note)
