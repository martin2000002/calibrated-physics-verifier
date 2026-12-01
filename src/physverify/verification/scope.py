"""Which checks a consumer leaves out (human-agreement study, generator comparison scorer, the
final table's real video rows): one place for the ids.

The ids are validated by the consumer against its check registry (``checked``), so a typo fails
loudly instead of excluding nothing. The ids decided by the preregistered rules come
from the decision record ``exclusions.json`` and are merged here, so no consumer reads it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pydantic import PrivateAttr

from physverify.checks._base import Check
from physverify.config.models import Settings
from physverify.core.errors import ConfigError, UsageError
from physverify.core.models import FrozenModel
from physverify.verification.check_set import active_checks_hash
from physverify.verification.exclusion_record import (
    ExclusionRecord,
    load_record,
    preregistered_exclusions,
)

SECTION = "check_scope"


class CheckScope(FrozenModel):
    exclude_checks: tuple[str, ...] = ()
    """Checks no consumer decides with: the record's ids plus any manual ones."""
    time_dependent_checks: tuple[str, ...] = ("R5b", "R4_jump", "R4_missing")
    """Checks whose magnitude depends on the clip's time base (fps): those that declare
    ``time_dependent`` (``checked`` refuses any other set)."""
    kept_when_excluding_time: tuple[str, ...] = ("R4_missing",)
    """Time-dependent checks a consumer keeps even when it leaves the time-dependent ones out
    (a subset of ``time_dependent_checks``)."""
    decision_record: str | None = None
    """The record of ``exclusions decide``, relative to ``paths.calibration_dir``."""
    require_decision_record: bool = False
    manual_deviation: str | None = None
    """Why manual ``exclude_checks`` are added to a record (a declared deviation)."""
    _record: ExclusionRecord | None = PrivateAttr(default=None)
    _manual: tuple[str, ...] = PrivateAttr(default=())

    @property
    def record(self) -> ExclusionRecord | None:
        return self._record

    @property
    def record_sha256(self) -> str | None:
        return None if self._record is None else self._record.sha256

    def excluded(self, *, time_dependent: bool) -> frozenset[str]:
        """``exclude_checks``, plus the time-dependent ones not kept when the consumer excludes
        them."""
        timed = set(self.time_dependent_checks) - set(self.kept_when_excluding_time)
        return frozenset((*self.exclude_checks, *(timed if time_dependent else ())))

    def checked(self, known: Mapping[str, type[Check]]) -> CheckScope:
        unknown = sorted(set(self.exclude_checks + self.time_dependent_checks) - set(known))
        if unknown:
            raise ConfigError(f"[{SECTION}] names unknown checks {unknown}; known: {sorted(known)}")
        stray = sorted(set(self.kept_when_excluding_time) - set(self.time_dependent_checks))
        if stray:
            raise ConfigError(
                f"[{SECTION}].kept_when_excluding_time {stray} are not in time_dependent_checks"
            )
        declared = sorted(check_id for check_id, check in known.items() if check.time_dependent)
        if sorted(self.time_dependent_checks) != declared:
            raise ConfigError(
                f"[{SECTION}].time_dependent_checks {list(self.time_dependent_checks)} differs "
                f"from the checks that declare time_dependent {declared}"
            )
        return self

    def with_record(self, record: ExclusionRecord) -> CheckScope:
        """This scope with the record's ids merged in; manual ids need a declared deviation."""
        if self.exclude_checks and not self.manual_deviation:
            raise ConfigError(
                f"[{SECTION}] has manual exclude_checks {list(self.exclude_checks)} next to the "
                "decision record: declare why in manual_deviation, or remove them"
            )
        return self._merged(record, record.exclude_checks)

    def preregistered(self) -> CheckScope:
        """This scope with the record's rules read at their preregistered bounds
        (``preregistered_exclusions``): itself when no rule was decided at another bound."""
        record = self._record
        if record is None:
            return self
        return self._unmerged()._merged(record, preregistered_exclusions(record))

    def _merged(self, record: ExclusionRecord, ids: tuple[str, ...]) -> CheckScope:
        merged = tuple(sorted({*self.exclude_checks, *ids}))
        scope = self.model_copy(update={"exclude_checks": merged})
        scope._record, scope._manual = record, self.exclude_checks
        return scope

    def _unmerged(self) -> CheckScope:
        return self.model_copy(update={"exclude_checks": self._manual})


def record_path(scope: CheckScope, calibration_dir: Path) -> Path | None:
    return None if scope.decision_record is None else calibration_dir / scope.decision_record


def check_scope(settings: Settings, checks: Mapping[str, type[Check]]) -> CheckScope:
    """``[check_scope]`` with the decision record merged, its ids checked against ``checks``."""
    scope = settings.section(SECTION, CheckScope)
    path = record_path(scope, settings.paths.calibration_dir)
    if path is None or not path.is_file():
        if scope.require_decision_record:
            raise ConfigError(
                f"[{SECTION}] requires a decision record and there is none at {path}: "
                "run `physverify exclusions decide`"
            )
        return scope.checked(checks)
    try:
        record = load_record(path, active_checks_hash(settings, checks))
    except UsageError as exc:
        raise ConfigError(str(exc)) from exc
    return scope.with_record(record).checked(checks)


def require_record_for(scope: CheckScope, *, calibrated: bool, artifact_sha256: str | None) -> None:
    """A calibrated rule is frozen only on a decision record of the same artifact."""
    if not calibrated:
        return
    record = scope.record
    if record is None:
        raise UsageError(
            "a calibrated rule needs the exclusion decision record: run "
            "`physverify exclusions decide` first"
        )
    if record.inputs.artifact_sha256 != artifact_sha256:
        raise UsageError(
            f"the decision record was decided on artifact {record.inputs.artifact_sha256[:12]}, "
            f"not the consumed {str(artifact_sha256)[:12]}: decide again"
        )
