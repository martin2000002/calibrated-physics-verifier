"""Development datasets: declared by name and version, read as calib by the calib-only commands."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pytest
from calibration_cases import DATASET, settings, synthetic_report

from physverify.app import plugins
from physverify.app.context import AppContext, GlobalOptions, Invocation
from physverify.app.sealing import refuse_sealed_null
from physverify.calibration.development import (
    calib_clips,
    development_clips,
    is_development,
    may_be_development,
    require_sealed,
)
from physverify.calibration.sealed_ledger import SealedSetError
from physverify.calibration.settings import calibration_settings
from physverify.config.models import Settings
from physverify.core.errors import UsageError
from physverify.datasets._base import GroundTruthStore, VideoSource
from physverify.datasets._kubric_synthetic import content_identity
from physverify.datasets.kubric_fresh import (
    SECTION,
    KubricFresh,
    KubricFreshBlind,
    KubricFreshOod,
    fresh_settings,
)
from physverify.schema.clip import ClipManifest, Split

CLIPS = synthetic_report(3, split=Split.EVAL, prefix="d").clips
DECLARED = settings(development_sets=[f"{DATASET}@v2"])
SECTION_VALUES = {
    "blind_scenes": ["s001"],
    "scenes_per_family": 1,
    "ood_scenes_per_family": 1,
    "ood_hdri_pool": "pool",
}


class PlainDataset:
    name: ClassVar[str] = DATASET

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        return CLIPS

    def video(self, clip: ClipManifest) -> VideoSource:
        raise NotImplementedError

    def ground_truth(self, clip: ClipManifest) -> GroundTruthStore | None:
        return None

    def fetch(self, subset: str | None, dest: Path) -> None:
        return None


class VersionedDataset(PlainDataset):
    def __init__(self, version: str) -> None:
        self._version = version

    def cache_identity(self) -> str:
        return content_identity(self._version, "fixture")

    def content_version(self) -> str:
        return self._version


class FreshRender(VersionedDataset):
    name: ClassVar[str] = "kubric_fresh"


def _stored_render(version: str) -> type[FreshRender]:
    """``kubric_fresh`` whose store holds ``version``; its sealed render is the configured one."""

    class StoredRender(FreshRender):
        def __init__(self, settings: Settings) -> None:
            super().__init__(version)

        @classmethod
        def sealed_version(cls, sections: Mapping[str, Any]) -> str:
            return KubricFresh.sealed_version(sections)

    return StoredRender


def test_the_committed_sets_hold_the_fresh_development_renders(
    make_settings: Callable[..., Settings],
) -> None:
    """The kubric_fresh development renders, the first run's spent test renders among them, are
    development sets; any other version of the name is not, and the sealed renders kubric_fresh
    reads by default (the second run's test) are neither."""
    committed = make_settings()
    declared = calibration_settings(committed)
    assert declared.development_sets == (
        "kubric_fresh@v2-fresh",
        "kubric_fresh@v2-dev-b2",
        "kubric_fresh@v2-dev-b3",
        "kubric_fresh@v2-dev-b4",
        "kubric_fresh@v2-dev-b5r3b",
        "kubric_fresh@v2-dev-b6r3b",
        "kubric_fresh@v2-dev-b7r3b",
        "kubric_synthetic@v1-precise-hdri-dev",
        "kubric_fresh@v3-test",
        "kubric_fresh@v3-test-r3b",
        "kubric_fresh@v2-dev-b5",
    )
    fresh = fresh_settings(committed)
    assert (fresh.version, fresh.ood_version) == ("v4-test", "v2-fresh-ood")
    for version, expected in (
        ("v2-fresh", True),
        ("v2-dev-b2", True),
        ("v2-dev-b3", True),
        ("v2-dev-b4", True),
        ("v2-dev-b5r3b", True),
        ("v2-dev-b6r3b", True),
        ("v2-dev-b7r3b", True),
        ("v2-fresh2", False),
        ("v3-test", True),
        ("v3-test-r3b", True),
        ("v2-dev-b5", True),
        ("v4-test", False),
        ("v4-test-r3b", False),
    ):
        assert is_development(FreshRender(version), declared) is expected
    for cls in (KubricFresh, KubricFreshOod, KubricFreshBlind):
        require_sealed(f"{cls.name}@{cls.sealed_version(committed.sections)}", declared)


def test_a_sealed_render_declared_a_development_set_is_refused() -> None:
    require_sealed(f"{DATASET}@v3", DECLARED)
    with pytest.raises(SealedSetError, match=f"{DATASET}@v2 is a sealed render and a declared"):
        require_sealed(f"{DATASET}@v2", DECLARED)


def test_the_sealed_fresh_versions_are_those_of_the_section() -> None:
    sections = {SECTION: {**SECTION_VALUES, "version": "a", "ood_version": "b"}}
    assert KubricFresh.sealed_version(sections) == "a"
    assert KubricFreshBlind.sealed_version(sections) == "a"
    assert KubricFreshOod.sealed_version(sections) == "b"


def test_a_development_set_names_its_version() -> None:
    with pytest.raises(ValueError, match="name@version"):
        settings(development_sets=[DATASET])


@pytest.mark.parametrize(
    ("source", "expected"),
    [(VersionedDataset("v2"), True), (VersionedDataset("v3"), False), (PlainDataset(), False)],
)
def test_only_the_declared_version_is_development(source: PlainDataset, expected: bool) -> None:
    assert is_development(source, DECLARED) is expected
    assert may_be_development(DATASET, DECLARED)
    assert not may_be_development("other", DECLARED)


def test_every_clip_of_a_development_set_is_calib() -> None:
    clips = calib_clips(VersionedDataset("v2"), "full", (), DECLARED)
    assert len(clips) == len(CLIPS) and {c.split for c in clips} == {Split.CALIB}


def test_another_version_keeps_its_splits() -> None:
    kept = development_clips(VersionedDataset("v3"), CLIPS, DECLARED)
    assert kept == list(CLIPS)


def test_another_version_has_no_calib_clip_to_fit() -> None:
    with pytest.raises(UsageError, match="no split=calib clip"):
        calib_clips(VersionedDataset("v3"), "full", (), DECLARED)


@pytest.mark.parametrize(
    ("stored", "sealed"),
    [("v3-test", False), ("v3-test-r3b", False), ("v2-dev-b5", False), ("v4-test", True)],
)
def test_the_committed_files_read_the_spent_tests_as_development_and_seal_the_new_one(
    config_dir: Path,
    environ: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    stored: str,
    sealed: bool,
) -> None:
    """A read of a first-run test render is a development read; the second run's test render is
    sealed (it is the configured sealed render, never a development set)."""
    kinds: Mapping[str, Any] = plugins.PLUGIN_KINDS
    datasets = kinds["datasets"]
    patched = {**kinds, "datasets": lambda: {**datasets(), "kubric_fresh": _stored_render(stored)}}
    monkeypatch.setattr(plugins, "PLUGIN_KINDS", MappingProxyType(patched))
    context = AppContext(Invocation(("physverify",), environ), GlobalOptions(config_dir))
    errors: list[str] = []
    if sealed:
        with pytest.raises(UsageError, match="sealed: kubric_fresh"):
            refuse_sealed_null(context, ["kubric_fresh"], err=errors.append)
        assert errors == []
    else:
        refuse_sealed_null(context, ["kubric_fresh"], err=errors.append)
        assert errors == [f"development set kubric_fresh@{stored}: not a sealed look"]
