"""``idph_dev``: a development set of the idph_collision archive with its own selection order. It
has none of the sealed selection's videos and is never sealed."""

from __future__ import annotations

from pathlib import Path

import pytest
from settings_factory import SettingsFactory

from physverify.app.context import AppContext, GlobalOptions, Invocation
from physverify.app.plugins import PLUGIN_KINDS
from physverify.app.sealing import refuse_sealed_null
from physverify.baselines.settings import load_vlm_comparison
from physverify.calibration.sealed_ledger import sealed_settings
from physverify.config.models import Settings
from physverify.core.digests import file_sha256
from physverify.core.errors import ConfigError, MissingInputError
from physverify.datasets._idph_dataset import SELECTION_FILE, idph_settings
from physverify.datasets._idph_selection import (
    HELD_OUT,
    TAKEN,
    IdphRow,
    IdphSelection,
    order_key,
)
from physverify.datasets._manifest_csv import parse_rows, write_rows
from physverify.datasets.idph_collision import IdphCollisionDataset
from physverify.datasets.idph_dev import IdphDevDataset

from .test_idph_collision import HEAD_ON, OVERRIDES, THREE, TWO
from .test_idph_collision import archive as archive
from .test_idph_collision import unpinned as unpinned

DEV, SEALED = "idph_dev", "idph_collision"
DEV_OVERRIDES = (*OVERRIDES, *(f"idph_dev.families.{f}.clips=2" for f in (TWO, THREE, HEAD_ON)))


@pytest.fixture
def settings(unpinned: Path, make_settings: SettingsFactory) -> Settings:
    return make_settings(*DEV_OVERRIDES)


def fetched(cls: type[IdphCollisionDataset] | type[IdphDevDataset], settings: Settings) -> Path:
    dest = settings.paths.raw_dir / cls.name
    cls(settings).fetch("full", dest)
    return dest / "selection"


def rows_of(selection: Path) -> list[IdphRow]:
    path = selection / "manifest.csv"
    return parse_rows(path.read_text(encoding="utf-8"), str(path), IdphRow)


def candidates_of(selection: Path) -> IdphSelection:
    return IdphSelection.model_validate_json((selection / SELECTION_FILE).read_text("utf-8"))


def test_the_plugin_is_registered_never_sealed_and_a_real_comparison_set(
    make_settings: SettingsFactory, config_dir: Path, environ: dict[str, str]
) -> None:
    assert PLUGIN_KINDS["datasets"]()[DEV] is IdphDevDataset
    committed = make_settings()
    assert DEV not in sealed_settings(committed).sets and SEALED in sealed_settings(committed).sets
    assert load_vlm_comparison(committed).set_of(DEV, "real").caption
    context = AppContext(Invocation(("physverify",), environ), GlobalOptions(config_dir))
    refuse_sealed_null(context, [DEV], err=lambda line: None)


def test_the_archive_filter_and_seen_stems_are_those_of_the_sealed_set(
    make_settings: SettingsFactory,
) -> None:
    committed = make_settings()
    dev, sealed = idph_settings(committed, DEV), idph_settings(committed, SEALED)
    for key in ("revision", "archive_sha256", "source", "min_height", "fps", "seen"):
        assert getattr(dev, key) == getattr(sealed, key), key
    assert (dev.archive_dir, dev.held_out, dev.order_salt) == (SEALED, SEALED, "dev:")
    assert {f: s.clips for f, s in dev.families.items()} == {TWO: 27, THREE: 27, HEAD_ON: 26}
    assert dev.manifest_sha256 is not None and sealed.manifest_sha256 is not None
    assert dev.manifest_sha256 != sealed.manifest_sha256


@pytest.mark.usefixtures("archive")
def test_the_sealed_selection_comes_first(settings: Settings) -> None:
    with pytest.raises(MissingInputError, match="that selection comes first"):
        fetched(IdphDevDataset, settings)


@pytest.mark.usefixtures("archive")
def test_the_development_selection_holds_none_of_the_sealed_videos(settings: Settings) -> None:
    sealed = fetched(IdphCollisionDataset, settings)
    dev = fetched(IdphDevDataset, settings)
    sealed_videos = {r.source_sha256 for r in rows_of(sealed)}
    dev_rows = rows_of(dev)
    assert dev_rows and not {r.source_sha256 for r in dev_rows} & sealed_videos
    examined = candidates_of(dev).candidates
    assert {c.sha256 for c in examined if c.status == HELD_OUT} == sealed_videos
    for family in (TWO, THREE, HEAD_ON):
        mine = [c for c in examined if c.family == family]
        assert all(c.order_key == order_key(family, c.file, "dev:") for c in mine)
        assert [c.order_key for c in mine] == sorted(c.order_key for c in mine)
        assert sum(c.status == TAKEN for c in mine) == 2
    assert {c.dataset for c in IdphDevDataset(settings).clips()} == {DEV}


@pytest.mark.usefixtures("archive")
def test_a_video_shared_with_the_sealed_selection_is_refused(settings: Settings) -> None:
    sealed = fetched(IdphCollisionDataset, settings)
    dev = fetched(IdphDevDataset, settings)
    taken = rows_of(dev)[0]
    rows = rows_of(sealed)
    write_rows(
        sealed / "manifest.csv",
        [*rows[:-1], rows[-1].model_copy(update={"source_sha256": taken.source_sha256})],
    )
    with pytest.raises(ConfigError, match=f"shares the videos of \\['{taken.clip_id}'\\]"):
        IdphDevDataset(settings).clips()


@pytest.mark.usefixtures("archive")
def test_the_sealed_manifest_must_match_its_pin(
    settings: Settings, make_settings: SettingsFactory
) -> None:
    sealed = fetched(IdphCollisionDataset, settings)
    sha = file_sha256(sealed / "manifest.csv")
    with pytest.raises(ConfigError, match="manifest_sha256 pins another"):
        fetched(
            IdphDevDataset,
            make_settings(*DEV_OVERRIDES, f'idph_collision.manifest_sha256="{"0" * 64}"'),
        )
    pinned = make_settings(*DEV_OVERRIDES, f'idph_collision.manifest_sha256="{sha}"')
    fetched(IdphDevDataset, pinned)
    assert len(IdphDevDataset(pinned).clips()) == 6
