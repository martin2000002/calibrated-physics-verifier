"""``own_real``: clips, scenes and detection queries read from a recording batch's manifest, each
video checked against its sha256, the manifest's sha256 in the cache identity (and its pin), and
the batch version in the sealed sets."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from repo_configs import CALIBRATION_FILE, SEALED_FILE, declare
from settings_factory import SettingsFactory

from physverify.app.context import AppContext, GlobalOptions, Invocation
from physverify.app.plugins import PLUGIN_KINDS
from physverify.app.sealing import refuse_sealed_null
from physverify.calibration.ledger_versions import looks_of
from physverify.config.models import Settings
from physverify.core.digests import file_sha256
from physverify.core.errors import ConfigError, MissingInputError, UsageError
from physverify.datasets._base import CacheIdentitySource, DatasetSource
from physverify.datasets._kubric_synthetic import content_identity
from physverify.datasets._versions import SealedRender, VersionedSource
from physverify.datasets.own_real import COLUMNS, OwnRealDataset
from physverify.schema.clip import ObjectQuery, Split, TimeSource

SIZE = (32, 24)
FRAMES = 5
CONTAINER_FPS = 30.0
ROWS = (
    {
        "clip_id": "drop__front_take1",
        "file": "drop/front_take1.mp4",
        "scenario": "drop",
        "view": "front",
        "take": "1",
        "fps": "",
        "queries": "red ball:1; wooden block",
        "notes": "hand visible at start, ok",
    },
    {
        "clip_id": "slide__side_take2",
        "file": "slide_side_2.mp4",
        "scenario": "slide",
        "view": "side",
        "take": "2",
        "fps": "120",
        "queries": "",
        "notes": "",
    },
)


def write_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), CONTAINER_FPS, SIZE)
    for i in range(FRAMES):
        writer.write(np.full((SIZE[1], SIZE[0], 3), 40 * i, np.uint8))
    writer.release()


def write_manifest(batch: Path, rows: tuple[dict[str, str], ...] = ROWS) -> Path:
    """The manifest of ``rows``, each with its video's sha256 unless the row gives one."""
    path = batch / "manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    hashed = [{"sha256": file_sha256(batch / row["file"]), **row} for row in rows]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(hashed)
    return path


@pytest.fixture
def settings(make_settings: SettingsFactory) -> Settings:
    return make_settings()


@pytest.fixture
def batch(settings: Settings) -> Path:
    """Batch v1 of the committed config: two tiny clips and their manifest."""
    root = settings.paths.raw_dir / "own_real" / "v1"
    for row in ROWS:
        write_video(root / row["file"])
    write_manifest(root)
    return root


def test_the_plugin_is_registered_with_versions_and_a_cache_identity(settings: Settings) -> None:
    assert PLUGIN_KINDS["datasets"]()["own_real"] is OwnRealDataset
    dataset = OwnRealDataset(settings)
    for protocol in (DatasetSource, VersionedSource, SealedRender, CacheIdentitySource):
        assert isinstance(dataset, protocol)
    assert dataset.content_version() == "v1"
    assert OwnRealDataset.sealed_version({"own_real": dict(settings.sections["own_real"])}) == "v1"


def test_clips_scenes_rates_and_queries_come_from_the_manifest(
    settings: Settings, batch: Path
) -> None:
    dataset = OwnRealDataset(settings)
    drop, slide = dataset.clips("full")
    assert [c.clip_id for c in dataset.clips()] == [drop.clip_id, slide.clip_id]
    assert (drop.dataset, drop.split, drop.scene_id) == ("own_real", Split.EVAL, "drop")
    assert drop.object_queries == (ObjectQuery("red ball", 1), ObjectQuery("wooden block", None))
    assert drop.time_source is TimeSource.CONTAINER_FPS
    assert drop.real_fps == pytest.approx(CONTAINER_FPS)
    assert (drop.n_frames, drop.width, drop.height) == (FRAMES, *SIZE)
    assert drop.video_path == str((batch / ROWS[0]["file"]).relative_to(settings.paths.data_dir))
    assert slide.object_queries == () and slide.scene_id == "slide"
    assert slide.time_source is TimeSource.DECLARED and slide.real_fps == pytest.approx(120.0)
    assert slide.container_fps == pytest.approx(CONTAINER_FPS)
    assert drop.license == "own recording" and dataset.ground_truth(drop) is None
    video = dataset.video(slide)
    assert video.real_fps == pytest.approx(120.0) and video.frames(0, 2).shape == (2, 24, 32, 3)


def test_the_manifest_sha256_is_the_cache_identity_and_may_be_pinned(
    make_settings: SettingsFactory, settings: Settings, batch: Path
) -> None:
    sha = file_sha256(batch / "manifest.csv")
    dataset = OwnRealDataset(settings)
    assert dataset.manifest_sha256() == sha
    assert dataset.cache_identity() == content_identity("v1", sha)
    assert len(OwnRealDataset(make_settings(f'own_real.manifest_sha256="{sha}"')).clips()) == 2
    write_manifest(batch, ROWS[:1])
    assert dataset.cache_identity() != content_identity("v1", sha)
    with pytest.raises(ConfigError, match="manifest_sha256 pins"):
        OwnRealDataset(make_settings(f'own_real.manifest_sha256="{sha}"')).clips()


def test_a_video_that_no_longer_matches_its_sha256_is_refused(
    settings: Settings, batch: Path
) -> None:
    dataset = OwnRealDataset(settings)
    assert len(dataset.clips()) == len(ROWS)
    video = batch / ROWS[1]["file"]
    video.write_bytes(video.read_bytes() + b"\0")
    with pytest.raises(ConfigError, match=f"the manifest lists .* for {ROWS[1]['clip_id']}"):
        dataset.clips()
    video.unlink()
    with pytest.raises(MissingInputError, match=f"the video of clip {ROWS[1]['clip_id']}"):
        dataset.clips()


def test_a_manifest_without_the_sha256_column_is_refused(settings: Settings, batch: Path) -> None:
    path = batch / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[c for c in COLUMNS if c != "sha256"])
        writer.writeheader()
        writer.writerows(ROWS)
    with pytest.raises(ConfigError, match="the header must name"):
        OwnRealDataset(settings).clips()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sha256": "abc"}, "manifest.csv row 2"),
        ({"take": "0"}, "manifest.csv row 2"),
        ({"queries": "ball:none"}, "manifest.csv row 2"),
        ({"clip_id": "drop__front_take1"}, "repeated clip ids"),
        ({"scenario": "drop", "view": "front", "take": "1"}, "repeated scenario/view/take"),
    ],
)
def test_an_invalid_or_repeated_row_is_refused(
    settings: Settings, batch: Path, change: dict[str, str], message: str
) -> None:
    write_manifest(batch, (ROWS[0], {**ROWS[1], **change}))
    with pytest.raises(ConfigError, match=message):
        OwnRealDataset(settings).clips()


def test_a_missing_manifest_a_wrong_header_and_fetch_are_refused(
    settings: Settings, tmp_path: Path
) -> None:
    dataset = OwnRealDataset(settings)
    with pytest.raises(MissingInputError, match="own_real@v1"):
        dataset.clips()
    path = settings.paths.raw_dir / "own_real" / "v1" / "manifest.csv"
    path.parent.mkdir(parents=True)
    path.write_text("clip_id,file\nx,x.mp4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="the header must name"):
        dataset.clips()
    with pytest.raises(UsageError, match="unknown own_real subset"):
        dataset.clips("everything")
    with pytest.raises(UsageError, match="recorded by hand"):
        dataset.fetch(None, tmp_path)


def test_a_sealed_batch_is_looked_at_by_version_and_kept_out_of_a_null(
    config_dir: Path, environ: dict[str, str]
) -> None:
    """Sealed whole, the committed batch names own_real@v1 in a look and is refused as a null set;
    a development batch read under its own version is not."""
    declare(config_dir, SEALED_FILE, "sets", '["own_real"]')
    declare(config_dir, CALIBRATION_FILE, "development_sets", '["own_real@dev1"]')
    errors: list[str] = []

    def context(env: dict[str, str]) -> AppContext:
        invocation = Invocation(("physverify",), {**environ, **env})
        return AppContext(invocation, GlobalOptions(config_dir))

    sealed = context({})
    source = OwnRealDataset(sealed.settings)
    assert looks_of(["own_real"], lambda name: source, sealed.settings.sections) == {
        "own_real": "own_real@v1"
    }
    with pytest.raises(UsageError, match="sealed: own_real"):
        refuse_sealed_null(sealed, ["own_real"], err=errors.append)
    refuse_sealed_null(
        context({"PHYSVERIFY__OWN_REAL__VERSION": "dev1"}), ["own_real"], err=errors.append
    )
    assert errors == ["development set own_real@dev1: not a sealed look"]
