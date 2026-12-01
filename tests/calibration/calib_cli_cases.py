"""Fake calib datasets and raw runners for the ``calibrate`` CLI tests: a base calib, an extension
(a ``checks_only`` subset scoped to R5b) and held-out clips."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pytest
from calibration_cases import DATASET, extension_report, merged, synthetic_report

from physverify.app import plugins
from physverify.config.models import Settings
from physverify.datasets._base import GroundTruthStore, ScopedSubset, VideoSource
from physverify.schema.clip import ClipManifest, Split
from physverify.verification.runner import VerificationReport

BASE = synthetic_report(24)
EXTRA = extension_report()
ALL = merged(BASE, EXTRA)
HELD = synthetic_report(4, seed=7, split=Split.EVAL, prefix="e")
EXTENSION = "calib_extra"
FAST = ("--set", "calibration.bootstrap=30", "--set", "calibration.folds=3")


class PlainDataset:
    """The base calib clips under every subset; ``clips(None)`` also lists the extension's."""

    name: ClassVar[str] = DATASET

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        return ALL.clips if subset is None else BASE.clips

    def video(self, clip: ClipManifest) -> VideoSource:
        raise NotImplementedError

    def ground_truth(self, clip: ClipManifest) -> GroundTruthStore | None:
        return None

    def fetch(self, subset: str | None, dest: Path) -> None:
        return None


class ExtendedDataset(PlainDataset):
    def scoped_subsets(self) -> tuple[ScopedSubset, ...]:
        return (ScopedSubset(EXTENSION, ("R5b",), EXTRA.clips),)


class DevFixtureDataset(PlainDataset):
    """The base calib and some held-out clips under every subset."""

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        return BASE.clips + HELD.clips


def only(report: VerificationReport, ids: set[str]) -> VerificationReport:
    return VerificationReport(
        results=tuple(r for r in report.results if r.clip_id in ids),
        table=tuple(r for r in report.table if r.clip_id in ids),
        clips=tuple(c for c in report.clips if c.clip_id in ids),
    )


class SubsetRunner:
    """The rows and results of the clips it is given."""

    def __init__(self, calls: list[int], report: VerificationReport = ALL) -> None:
        self.calls = calls
        self.report = report

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        self.calls.append(len(clips))
        return only(self.report, {c.clip_id for c in clips})


class CalibRunner:
    """The base calib's report whatever it is given."""

    def __init__(self, calls: list[int]) -> None:
        self.calls = calls

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        self.calls.append(len(clips))
        return BASE


def use(monkeypatch: pytest.MonkeyPatch, dataset: type[PlainDataset]) -> None:
    kinds: Mapping[str, Any] = plugins.PLUGIN_KINDS
    datasets = kinds["datasets"]
    patched = {**kinds, "datasets": lambda: {**datasets(), DATASET: dataset}}
    monkeypatch.setattr(plugins, "PLUGIN_KINDS", MappingProxyType(patched))


def run_dir_of(out: str) -> Path:
    return Path(out.split("run: ")[1].split()[0])
