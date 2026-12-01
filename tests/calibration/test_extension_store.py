"""The extension-store pieces below the CLI: the settings, the relabelling into
``<version>/<id>``, exclusive checks in ``LevelData`` and a store's sigma pairs measured on its own
manifests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from calib_cli_cases import BASE
from calibration_cases import CHECKS, config, pair_units, settings
from pydantic import ValidationError
from store_cases import STORE, STORE_NAME, STORE_SUBSET, STORED

from physverify.calibration import extension_store
from physverify.calibration.collect import SigmaPairs, level_data
from physverify.calibration.dev_folds import scene_folds
from physverify.calibration.extension import Extension, StorePart, joined
from physverify.calibration.extension_store import (
    STORE_SEPARATOR,
    applicable,
    relabelled,
    relabelled_clip,
    store_run,
    stored_id,
)
from physverify.calibration.fit import LevelData, fit_checks
from physverify.calibration.session import Session
from physverify.calibration.settings import ExtensionStore
from physverify.calibration.sigma_recalibration import SigmaPair
from physverify.calibration.stratified import family_map
from physverify.datasets._base import DatasetSource
from physverify.schema.checks import InputLevel
from physverify.schema.clip import ClipManifest, Split
from physverify.synth.plan import family_of
from physverify.verification.runner import VerificationReport

EXCLUSIVE = ExtensionStore(version=STORE, subset=STORE_SUBSET, checks_only=("R5b",), exclusive=True)


def entry(**update: object) -> dict[str, object]:
    return {"version": STORE, "subset": STORE_SUBSET, "checks_only": ["R5b"], **update}


def test_no_store_is_read_by_default() -> None:
    assert settings().extension_stores == ()


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"extension_stores": [entry(), entry()]}, "repeats versions ['v-store']"),
        ({"extension_stores": [entry(version="a/b")]}, "must be one directory name"),
        ({"extension_stores": [entry(version="..")]}, "must be one directory name"),
        ({"extension_stores": [entry(checks_only=[])]}, "checks_only"),
        (
            {"extension_stores": [entry()], "development_sets": [f"kubric_synthetic@{STORE}"]},
            "reads development sets",
        ),
        (
            {"extension_stores": [entry(exclusive=True), entry(version="other")]},
            "non-exclusive stores name exclusive checks ['other: R5b']",
        ),
    ],
)
def test_a_store_settings_refuses(update: dict[str, object], error: str) -> None:
    with pytest.raises(ValidationError, match=error.replace("[", r"\[").replace("]", r"\]")):
        settings(**update)


def test_a_store_id_lives_in_its_version() -> None:
    clip = STORED.clips[0]
    moved = relabelled_clip(STORE, clip)
    assert (
        moved.clip_id == f"{STORE}{STORE_SEPARATOR}{clip.clip_id}" == stored_id(STORE, clip.clip_id)
    )
    assert moved.scene_id == stored_id(STORE, clip.scene_id or "")
    report = relabelled(STORE, STORED)
    ids = {c.clip_id for c in report.clips}
    assert {r.clip_id for r in report.results} <= ids and {r.clip_id for r in report.table} <= ids


def test_a_relabelled_scene_keeps_its_family_under_the_version() -> None:
    assert family_of("calib-f3-extra-v2/f3_collision-s000") == "calib-f3-extra-v2/f3_collision"
    scenes = ["f3_collision-s000", stored_id("calib-f3-extra-v2", "f3_collision-s000")]
    families = family_map(scenes, family_of)
    assert families is not None
    assert families.names == ("calib-f3-extra-v2/f3_collision", "f3_collision")


@dataclass(frozen=True)
class _Source:
    name: str
    version: str | None = None

    def content_version(self) -> str:
        return self.version or ""


def test_stores_apply_to_the_calibration_dataset_alone() -> None:
    cal = settings(dataset="kubric_synthetic", extension_stores=[entry()])
    assert applicable(cast(DatasetSource, _Source("kubric_synthetic")), cal) == cal.extension_stores
    assert applicable(cast(DatasetSource, _Source("kubric_fresh")), cal) == ()


def _part() -> StorePart:
    clips = tuple(relabelled_clip(STORE, c) for c in STORED.clips)
    return StorePart(STORE_NAME, EXCLUSIVE, cast(DatasetSource, object()), STORED.clips, clips)


def _level(report: VerificationReport, extension: Extension | None = None) -> LevelData:
    scope = (extension or Extension()).scope
    return level_data(InputLevel.ORACLE, report, CHECKS, config(), split=Split.CALIB, scope=scope)


def _exclusive() -> LevelData:
    return _level(joined(BASE, relabelled(STORE, STORED)), Extension(stores=(_part(),)))


def test_an_exclusive_check_is_fitted_on_the_store_alone() -> None:
    base, exclusive = _level(BASE), _exclusive()
    alone = _level(relabelled(STORE, STORED), Extension(stores=(_part(),)))
    assert {r.scene_id.split(STORE_SEPARATOR)[0] for r in exclusive.check_rows("R5b")} == {STORE}
    assert exclusive.check_rows("R5b") == alone.check_rows("R5b")
    for check in ("R1", "R3a"):
        assert exclusive.check_rows(check) == base.check_rows(check)
    before, after = fit_checks(base, CHECKS, config()), fit_checks(exclusive, CHECKS, config())
    assert {c: before[c] for c in ("R1", "R3a")} == {c: after[c] for c in ("R1", "R3a")}
    assert after["R5b"] == fit_checks(alone, CHECKS, config())["R5b"]


def test_the_base_folds_and_rows_stay_the_bases() -> None:
    cal = config().calibration
    base, exclusive = _level(BASE), _exclusive()
    own = {r.scene_id for r in base.rows}
    folds = [fold & own for fold in scene_folds([exclusive], cal)]
    assert folds == list(scene_folds([base], cal))
    assert exclusive.results[: len(base.results)] == base.results


def _pair(scene: str, check_id: str) -> SigmaPair:
    return SigmaPair(scene, check_id, 1.0, 1.0, 0.1, *pair_units(check_id))


def test_an_exclusive_checks_sigma_pairs_are_the_stores() -> None:
    store_scene = stored_id(STORE, "s000")
    pairs = (_pair("s000", "R5b"), _pair(store_scene, "R5b"), _pair("s000", "R1"))
    data = LevelData(
        InputLevel.PERCEIVED,
        (),
        (),
        pairs,
        extension_scenes=frozenset({store_scene}),
        exclusive_checks=frozenset({"R5b"}),
    )
    assert data.check_pairs("R5b") == [pairs[1]] and data.check_pairs("R1") == [pairs[2]]
    unmeasured = LevelData(InputLevel.PERCEIVED, (), (), None)
    assert unmeasured.check_pairs("R5b") == []


@dataclass
class _Session:
    """What ``store_run`` reads of a session; records the clips each call is handed."""

    handed: list[str] = field(default_factory=list)
    lookups: list[object] = field(default_factory=list)
    echoed: list[str] = field(default_factory=list)
    config: Any = field(default_factory=config)

    def raw_runner(self) -> _Session:
        return self

    def input_source(self, dataset: object, level: InputLevel) -> object:
        return dataset

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        self.handed += [c.clip_id for c in clips]
        return STORED

    def subject_lookup(self, source: object) -> str:
        self.lookups.append(source)
        return "store lookup"

    def echo(self, line: str) -> None:
        self.echoed.append(line)


def test_store_pairs_are_measured_on_its_own_manifests(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[set[str], object]] = []

    def measure(
        oracle: VerificationReport, perceived: VerificationReport, lookup: object, iou: float
    ) -> SigmaPairs:
        seen.append(({c.clip_id for c in perceived.clips}, lookup))
        return SigmaPairs((_pair("s000", "R5b"),), ("s001__none",))

    monkeypatch.setattr(extension_store, "sigma_pairs", measure)
    session, part = _Session(), _part()
    levels = (InputLevel.ORACLE, InputLevel.PERCEIVED)
    found = store_run(cast(Session, session), Extension(stores=(part,)), levels, no_sigma=False)
    assert seen == [({c.clip_id for c in STORED.clips}, "store lookup")]
    assert session.lookups == [part.source]
    assert not [i for i in session.handed if STORE_SEPARATOR in i]
    assert [p.scene_id for p in found.pairs] == [stored_id(STORE, "s000")]
    assert {c.clip_id for c in found.clips} == {c.clip_id for c in part.clips}
    assert session.echoed == [f"sigma pairs: 1 in {STORE_NAME} (1 clips without a subject map)"]
