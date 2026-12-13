"""The null that u_B1 is set on (B1 of clean clips) and the strictest cut over one or more sets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from physverify.baselines.records import Cuts, NullSet
from physverify.baselines.settings import KUBRIC_CLEAN, POOLED, NullSpec
from physverify.baselines.stats import clean_cut
from physverify.core.errors import MissingInputError
from physverify.finetune.scorers.graded import VoteAt


@dataclass(frozen=True)
class NullValues:
    """B1 of each listed clip of one set; None where no check graded the clip."""

    dataset: str
    subset: str | None
    values: tuple[float | None, ...]

    @property
    def scored(self) -> list[float]:
        return [v for v in self.values if v is not None]


@dataclass(frozen=True)
class CutBasis:
    """What a cut is read under: the artifact, the checks left out and the vote."""

    calibration_dataset: str
    calibration_sha256: str
    excluded: frozenset[str]
    vote: VoteAt


def null_cuts(config: NullSpec, sets: Sequence[NullValues], basis: CutBasis) -> Cuts:
    """The cut of ``config``'s null over ``sets``; the sets and the rule are recorded for a real
    null only (the calibration set is ``calibration_dataset``)."""
    _require_scored(sets, config.null_min_scored)
    u_b1 = _combined(sets, config)
    real = config.null_source != KUBRIC_CLEAN
    return Cuts(
        u_b1=u_b1,
        clean_fpr=config.clean_fpr,
        n_clean=sum(len(found.scored) for found in sets),
        calibration_dataset=basis.calibration_dataset,
        calibration_sha256=basis.calibration_sha256,
        excluded_checks=tuple(sorted(basis.excluded)),
        null_source=config.null_source,
        null_sets=tuple(_recorded(found, u_b1, config.clean_fpr) for found in sets) if real else (),
        null_combine=config.null_combine if real else POOLED,
        vote=basis.vote,
    )


def _combined(sets: Sequence[NullValues], config: NullSpec) -> float | None:
    """The largest per-set cut, or None when a set has none. This is ``strictest`` and also
    ``pooled``, which the settings allow only on the one set of the calibration null."""
    cuts = [clean_cut(found.scored, config.clean_fpr) for found in sets]
    present = [cut for cut in cuts if cut is not None]
    return max(present) if present and len(present) == len(cuts) else None


def _require_scored(sets: Sequence[NullValues], minimum: int) -> None:
    short = [
        f"{found.dataset} ({len(found.scored)})" for found in sets if len(found.scored) < minimum
    ]
    if short:
        raise MissingInputError(
            f"null sets with fewer than {minimum} clips with a B1 value: {', '.join(short)}; the "
            "cut is not set (null_min_scored)"
        )


def _recorded(found: NullValues, u_b1: float | None, clean_fpr: float) -> NullSet:
    scored = found.scored
    return NullSet(
        dataset=found.dataset,
        subset=found.subset,
        clips=len(found.values),
        n=len(scored),
        cut=clean_cut(scored, clean_fpr),
        flagged=None if u_b1 is None else sum(v > u_b1 for v in scored),
    )
