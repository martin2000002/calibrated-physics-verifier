"""B1 read more than one way from one run of the checks: the configured reading and, beside it,
the first run's configuration, each with its own null of u_B1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from physverify.baselines.null import NullValues
from physverify.baselines.settings import NullSpec
from physverify.baselines.verifier_values import B1
from physverify.calibration.clip_values import ClipValueOf
from physverify.schema.checks import CheckResult

ClipResults = Mapping[str, Sequence[CheckResult]]


@dataclass(frozen=True)
class B1Reading:
    """How B1 is read (``b1``: its vote and exclusions) and how u_B1 is set (``null``)."""

    null: NullSpec
    b1: B1


def clip_values(results: ClipResults, value_of: ClipValueOf) -> dict[str, float | None]:
    """Each clip's value; None where no check gave a result."""
    return {clip_id: value_of(found) if found else None for clip_id, found in results.items()}


@dataclass(frozen=True)
class ScoredSet:
    """One null set's clips with their check results, run once for every reading."""

    dataset: str
    subset: str | None
    results: ClipResults

    def values(self, value_of: ClipValueOf) -> NullValues:
        return NullValues(
            self.dataset, self.subset, tuple(clip_values(self.results, value_of).values())
        )
