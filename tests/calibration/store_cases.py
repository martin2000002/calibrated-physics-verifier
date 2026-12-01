"""Fake extension stores for the ``calibrate`` CLI tests: another rendered version of the fixture
dataset whose calib clips reuse the base's scene and clip ids, and a runner that answers each
source with its own report and records every clip a source is handed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import ClassVar

from calib_cli_cases import ALL, EXTENSION, EXTRA, PlainDataset, only
from calibration_cases import DATASET, extension_report

from physverify.config.models import Settings
from physverify.core.errors import UsageError
from physverify.datasets._base import GroundTruthStore, ScopedSubset, VideoSource
from physverify.schema.clip import ClipManifest, Split
from physverify.verification.runner import VerificationReport

STORE = "v-store"
STORE_SUBSET = "extra"
STORE_NAME = f"{STORE}/{STORE_SUBSET}"


def _colliding(report: VerificationReport) -> VerificationReport:
    """``report`` with its ``x###`` scenes renamed ``s###``: the base calib's own scene ids."""

    def renamed(name: str) -> str:
        return "s" + name[1:] if name.startswith("x") else name

    return VerificationReport(
        results=tuple(replace(r, clip_id=renamed(r.clip_id)) for r in report.results),
        table=tuple(replace(r, clip_id=renamed(r.clip_id)) for r in report.table),
        clips=tuple(
            replace(c, clip_id=renamed(c.clip_id), scene_id=renamed(c.scene_id or c.clip_id))
            for c in report.clips
        ),
    )


STORED = _colliding(extension_report(seed=3))


def store_entry(
    version: str = STORE,
    *,
    exclusive: bool = True,
    checks: str = '"R5b"',
    subset: str = STORE_SUBSET,
) -> str:
    return (
        f'{{version="{version}", subset="{subset}", checks_only=[{checks}], '
        f"exclusive={str(exclusive).lower()}}}"
    )


def store_flags(*entries: str) -> tuple[str, ...]:
    """The fixture as the calibration dataset, with ``entries`` (one exclusive R5b store)."""
    stores = ", ".join(entries or (store_entry(),))
    return (
        "--set",
        f"calibration.dataset={DATASET}",
        "--set",
        f"calibration.extension_stores=[{stores}]",
    )


class Handed:
    """Every clip id a dataset source or the runner was handed."""

    ids: ClassVar[list[str]] = []


class StoreSource(PlainDataset):
    """Version ``version`` of the fixture: ``STORED`` under ``STORE_SUBSET``."""

    report: ClassVar[VerificationReport] = STORED
    identity: ClassVar[str | None] = None

    def __init__(self, settings: Settings, version: str) -> None:
        super().__init__(settings)
        self.version = version

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        if subset != STORE_SUBSET:
            raise UsageError(f"subset {subset!r} is not in the plan of {self.version}")
        return self.report.clips

    def video(self, clip: ClipManifest) -> VideoSource:
        Handed.ids.append(clip.clip_id)
        raise NotImplementedError

    def ground_truth(self, clip: ClipManifest) -> GroundTruthStore | None:
        Handed.ids.append(clip.clip_id)
        return None

    def cache_identity(self) -> str | None:
        return self.identity or f"fixture@{self.version}"


class EvalOnlyStore(StoreSource):
    report = replace(STORED, clips=tuple(replace(c, split=Split.EVAL) for c in STORED.clips))


class StoredDataset(PlainDataset):
    """The base calib, able to read another rendered version of itself."""

    store: ClassVar[type[StoreSource]] = StoreSource

    def ground_truth(self, clip: ClipManifest) -> GroundTruthStore | None:
        Handed.ids.append(clip.clip_id)
        return None

    def at_version(self, version: str) -> StoreSource:
        return self.store(self._settings, version)


class ExtendedStoredDataset(StoredDataset):
    def scoped_subsets(self) -> tuple[ScopedSubset, ...]:
        return (ScopedSubset(EXTENSION, ("R5b",), EXTRA.clips),)


class PartlyCoveredDataset(StoredDataset):
    def scoped_subsets(self) -> tuple[ScopedSubset, ...]:
        return (ScopedSubset(EXTENSION, ("R1", "R5b"), EXTRA.clips),)


class SharedIdentityDataset(StoredDataset):
    """A base whose stores carry its own cache identity."""

    class _Same(StoreSource):
        identity = "fixture@same"

    store = _Same

    def cache_identity(self) -> str:
        return "fixture@same"


class SourceRunner:
    """Each source's own rows (``STORED`` for a store, ``base`` otherwise); records the calls."""

    def __init__(self, calls: list[tuple[str | None, int]], base: VerificationReport = ALL) -> None:
        self.calls = calls
        self.base = base

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        store = isinstance(source, StoreSource)
        self.calls.append((source.version if store else None, len(clips)))
        Handed.ids.extend(c.clip_id for c in clips)
        report = source.report if isinstance(source, StoreSource) else self.base
        return only(report, {c.clip_id for c in clips})
