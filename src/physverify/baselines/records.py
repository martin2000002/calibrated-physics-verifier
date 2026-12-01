"""What ``baselines compare`` writes: the cut u_B1 (``cuts.json``) and, per part, every clip's label
with its B1 and judge score under the look's freeze (``kubric.json``, ``real.json``)."""

from __future__ import annotations

from typing import Final

from physverify.baselines.settings import KUBRIC_CLEAN, POOLED, NullCombine, NullSource, Part
from physverify.core.models import ReportModel, absent_when_default
from physverify.finetune.scorers.graded import VoteAt

CUTS_FILE: Final = "cuts.json"
PART_FILES: Final[dict[Part, str]] = {"kubric": "kubric.json", "real": "real.json"}


class ClipRow(ReportModel):
    """``scene`` is the resampling unit (the clip itself on a real set); ``judge`` is None when
    the judge gave no readable score. ``b1_v3`` is B1 under the first run's configuration
    (``Cuts.v3``), left out of the file where it is None (as in every file without that cut)."""

    clip_id: str
    scene: str
    perturbed: bool
    b1: float | None
    judge: float | None
    b1_v3: float | None = absent_when_default(None)


class NullSet(ReportModel):
    """One real development set of a null: its clips listed, the ``n`` of them with a B1 value,
    its own cut and how many of its clips B1 > u_B1 flags (None without a cut)."""

    dataset: str
    subset: str | None
    clips: int
    n: int
    cut: float | None
    flagged: int | None


class Cuts(ReportModel):
    """u_B1 from clean clips only (in-sample, development data): the calibration set's
    (``null_source`` kubric_clean, the null keys left out) or every clip of ``null_sets``,
    combined by ``null_combine``. ``n_clean`` counts the clips with a B1 value;
    ``calibration_sha256`` is the artifact B1 is read under, fitted on ``calibration_dataset``,
    with the ``[graded_score]`` ``vote`` (None in a file written before it was recorded, when
    every B1 voted at the centre). ``v3`` is the cut of the first run's configuration from the
    same call, with its own vote, null and exclusions; None without one."""

    u_b1: float | None
    clean_fpr: float
    n_clean: int
    calibration_dataset: str
    calibration_sha256: str
    excluded_checks: tuple[str, ...]
    null_source: NullSource = absent_when_default(KUBRIC_CLEAN)
    null_sets: tuple[NullSet, ...] = absent_when_default(())
    null_combine: NullCombine = absent_when_default(POOLED)
    vote: VoteAt | None = absent_when_default(None)
    v3: Cuts | None = absent_when_default(None)


class SetRows(ReportModel):
    dataset: str
    subset: str | None
    scores_sha256: str
    stamps: tuple[str, ...]
    rows: tuple[ClipRow, ...]


class PartRows(ReportModel):
    """``freeze`` and ``looks`` (ledger lines of this command under that freeze, this one
    included) are None and 0 on development sets, which write no ledger line."""

    part: Part
    judge: str
    cut: float
    cuts: Cuts
    cuts_sha256: str
    freeze: str | None
    looks: int
    sets: tuple[SetRows, ...]
