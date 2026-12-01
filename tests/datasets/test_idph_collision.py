"""``idph_collision``: the mechanical selection over a fabricated extracted archive (three scene
families of tiny 240 fps videos), the resampling to 30 fps by timestamps, the manifest it writes
with a sha256 per clip, and the set's place among the sealed sets."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from repo_configs import undeclare
from settings_factory import SettingsFactory

from physverify.app.context import AppContext, GlobalOptions, Invocation
from physverify.app.plugins import PLUGIN_KINDS
from physverify.app.sealing import refuse_sealed_null
from physverify.calibration.ledger_versions import looks_of
from physverify.config.models import Settings
from physverify.core.download import MANIFEST_FILE, read_manifest
from physverify.core.errors import ConfigError, MissingInputError, UsageError
from physverify.datasets import _idph_selection
from physverify.datasets._base import CacheIdentitySource, DatasetSource
from physverify.datasets._idph_dataset import SELECTION_FILE
from physverify.datasets._idph_selection import (
    COPY,
    FAILED,
    SEEN,
    TAKEN,
    TOO_LOW,
    TOO_SHORT,
    UNUSED,
    IdphRow,
    IdphSelection,
    order_key,
    picked_frames,
    resampled,
    transcode,
)
from physverify.datasets._kubric_synthetic import content_identity
from physverify.datasets._manifest_csv import parse_rows
from physverify.datasets._versions import SealedRender, VersionedSource
from physverify.datasets.idph_collision import IdphCollisionDataset
from physverify.schema.clip import ObjectQuery, Split, TimeSource

NAME = "idph_collision"
SOURCE_FPS = 240.0
WIDE, LOW = (64, 48), (64, 32)
TWO, THREE, HEAD_ON = (
    "single_ball_single_ball_collision",
    "single_ball_double_ball_collision",
    "two_ball_head_on_collision",
)
REVISION = "641e52f4aed7f6e9ed2589fe7d92f9c1c75ccca0"
ARCHIVE = b"the downloaded archive"
"""The bytes of the kept ``collision.tar.gz``, pinned by ``OVERRIDES``."""
OVERRIDES = (
    "idph_collision.min_height=40",
    f'idph_collision.archive_sha256="{hashlib.sha256(ARCHIVE).hexdigest()}"',
    f"idph_collision.families.{TWO}.clips=2",
    f"idph_collision.families.{THREE}.clips=2",
    f"idph_collision.families.{HEAD_ON}.clips=1",
)
SECONDS = {"IMG_0001": 2.5, "IMG_0002": 2.2, "IMG_0003": 3.0, "IMG_0004": 2.1}
"""The eligible videos of every family; each family also has one seen, one low and one short."""


def write_video(path: Path, seconds: float, size: tuple[int, int] = WIDE, shade: int = 0) -> None:
    """A 240 fps video whose frame ``i`` is the flat grey ``(i + shade) % 251``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), SOURCE_FPS, size)
    for i in range(round(seconds * SOURCE_FPS)):
        writer.write(np.full((size[1], size[0], 3), (i + shade) % 251, np.uint8))
    writer.release()


def videos_of(root: Path, family: str) -> Path:
    return root / "collision" / "scenes" / family / "video"


def kept_archive(root: Path) -> Path:
    path = root / "collision.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ARCHIVE)
    return path


@pytest.fixture
def unpinned(config_dir: Path) -> Path:
    """The configs without the committed manifest pins, which name the real selections."""
    for name in (NAME, "idph_dev"):
        undeclare(config_dir, f"datasets/{name}.toml", "manifest_sha256")
    return config_dir


@pytest.fixture
def settings(unpinned: Path, make_settings: SettingsFactory) -> Settings:
    return make_settings(*OVERRIDES)


@pytest.fixture
def archive(settings: Settings) -> Path:
    """The extracted archive under the dataset's raw directory."""
    root = settings.paths.raw_dir / NAME
    for index, family in enumerate((TWO, THREE, HEAD_ON)):
        videos = videos_of(root, family)
        for shade, (stem, seconds) in enumerate(SECONDS.items(), start=10 * index):
            write_video(videos / f"{stem}.mp4", seconds, shade=shade)
        write_video(videos / "IMG_1210.mp4", 2.5, shade=10 * index + 5)
        write_video(videos / "IMG_0900.mp4", 2.5, LOW, shade=10 * index + 6)
        write_video(videos / "IMG_0901.mp4", 1.5, shade=10 * index + 7)
    kept_archive(root)
    return root


def fetched(settings: Settings) -> IdphCollisionDataset:
    dataset = IdphCollisionDataset(settings)
    dataset.fetch("full", settings.paths.raw_dir / NAME)
    return dataset


def stored_selection(settings: Settings) -> IdphSelection:
    path = settings.paths.raw_dir / NAME / "selection" / SELECTION_FILE
    return IdphSelection.model_validate_json(path.read_text(encoding="utf-8"))


def test_the_plugin_is_registered_with_versions_and_a_cache_identity(settings: Settings) -> None:
    assert PLUGIN_KINDS["datasets"]()[NAME] is IdphCollisionDataset
    dataset = IdphCollisionDataset(settings)
    for protocol in (DatasetSource, VersionedSource, CacheIdentitySource):
        assert isinstance(dataset, protocol)
    assert not isinstance(dataset, SealedRender)


@pytest.mark.usefixtures("archive")
def test_each_family_takes_its_first_eligible_videos_by_the_sha256_of_its_name(
    settings: Settings,
) -> None:
    fetched(settings)
    examined = stored_selection(settings).candidates
    for family, quota in ((TWO, 2), (THREE, 2), (HEAD_ON, 1)):
        mine = [c for c in examined if c.family == family]
        assert [c.order_key for c in mine] == sorted(c.order_key for c in mine)
        assert all(c.order_key == order_key(family, c.file) for c in mine)
        eligible = [c.file for c in mine if c.status in (TAKEN, UNUSED)]
        assert [c.file for c in mine if c.status == TAKEN] == eligible[:quota]
        status = {c.file: c.status for c in mine}
        assert (status["IMG_1210.mp4"], status["IMG_0900.mp4"]) == (SEEN, TOO_LOW)
        assert status["IMG_0901.mp4"] == TOO_SHORT


@pytest.mark.usefixtures("archive")
def test_the_selection_counts_each_familys_files_by_rule(settings: Settings) -> None:
    fetched(settings)
    counts = stored_selection(settings).counts
    for family, quota in ((TWO, 2), (THREE, 2), (HEAD_ON, 1)):
        found = counts[family]
        assert (found.files, found.seen, found.too_low, found.too_short) == (7, 1, 1, 1)
        assert (found.copies, found.held_out, found.undecodable, found.failed) == (0, 0, 0, 0)
        assert (found.eligible, found.taken) == (4, quota)


@pytest.mark.usefixtures("archive")
def test_a_family_whose_files_all_fail_the_filter_adds_no_clip(settings: Settings) -> None:
    """Its quota is not made up by another family."""
    for stem in SECONDS:
        (videos_of(settings.paths.raw_dir / NAME, HEAD_ON) / f"{stem}.mp4").unlink()
    clips = fetched(settings).clips()
    counts = stored_selection(settings).counts[HEAD_ON]
    assert (counts.files, counts.eligible, counts.taken) == (3, 0, 0)
    assert len(clips) == 4 and HEAD_ON not in {c.scene_id for c in clips}


@pytest.mark.usefixtures("archive")
def test_the_clips_are_clean_30_fps_with_the_family_as_scene_and_its_queries(
    settings: Settings,
) -> None:
    clips = fetched(settings).clips("full")
    assert len(clips) == 5
    assert {c.scene_id for c in clips} == {TWO, THREE, HEAD_ON}
    for clip in clips:
        count = 3 if clip.scene_id == THREE else 2
        assert clip.object_queries == (ObjectQuery("ball", count),)
        assert (clip.dataset, clip.split, clip.license) == (NAME, Split.EVAL, "Apache-2.0")
        assert clip.time_source is TimeSource.CONTAINER_FPS
        assert clip.real_fps == pytest.approx(30.0)
        family, stem = clip.clip_id.split("__")
        assert family == clip.scene_id
        last = (round(SECONDS[stem] * SOURCE_FPS) - 1) / SOURCE_FPS
        assert clip.n_frames == int(last * 30 + 1e-9) + 1


@pytest.mark.usefixtures("archive")
def test_the_manifest_pins_each_clip_and_names_the_version_and_identity(
    settings: Settings, make_settings: SettingsFactory
) -> None:
    dataset = fetched(settings)
    sha = dataset.manifest_sha256()
    assert dataset.content_version() == f"{REVISION[:12]}-{sha[:12]}"
    assert dataset.cache_identity() == content_identity(dataset.content_version(), sha)
    fetch_manifest = read_manifest(settings.paths.raw_dir / NAME / MANIFEST_FILE)
    assert fetch_manifest is not None and len(fetch_manifest.clips) == 5
    listed = {f.relative: f.sha256 for f in fetch_manifest.files}
    assert listed["selection/manifest.csv"] == sha and len(listed) == 7
    pinned = make_settings(*OVERRIDES, f'idph_collision.manifest_sha256="{sha}"')
    assert len(IdphCollisionDataset(pinned).clips()) == 5
    clip = dataset.clips()[0]
    video = settings.paths.data_dir / clip.video_path
    video.write_bytes(video.read_bytes() + b"\0")
    with pytest.raises(ConfigError, match=f"the manifest lists .* for {clip.clip_id}"):
        dataset.clips()


@pytest.mark.usefixtures("archive")
def test_a_second_selection_writes_the_same_bytes_and_a_made_one_is_kept(
    settings: Settings, make_settings: SettingsFactory
) -> None:
    first = fetched(settings).manifest_sha256()
    selection = settings.paths.raw_dir / NAME / "selection"
    shutil.rmtree(selection)
    assert fetched(settings).manifest_sha256() == first
    mtime = (selection / "manifest.csv").stat().st_mtime_ns
    fetched(settings)
    assert (selection / "manifest.csv").stat().st_mtime_ns == mtime
    with pytest.raises(UsageError, match="a selection is fixed once made"):
        fetched(make_settings(*OVERRIDES, "idph_collision.min_seconds=2.4"))


@pytest.mark.usefixtures("archive")
def test_a_video_in_two_families_or_twice_in_one_belongs_to_the_first_by_name(
    settings: Settings,
) -> None:
    """A byte-identical copy is left out of the family later by name (two_ball_head_on after
    single_ball_single_ball) and of the later place in its own family's order."""
    root = settings.paths.raw_dir / NAME
    shutil.copy(videos_of(root, TWO) / "IMG_0001.mp4", videos_of(root, HEAD_ON) / "IMG_0001.mp4")
    shutil.copy(videos_of(root, THREE) / "IMG_0002.mp4", videos_of(root, THREE) / "IMG_0777.mp4")
    clips = fetched(settings).clips()
    selection = stored_selection(settings)
    status = {(c.family, c.file): c.status for c in selection.candidates}
    assert status[(TWO, "IMG_0001.mp4")] != COPY
    assert status[(HEAD_ON, "IMG_0001.mp4")] == COPY
    names = [c.file for c in selection.candidates if c.family == THREE]
    first, second = sorted(("IMG_0002.mp4", "IMG_0777.mp4"), key=names.index)
    assert status[(THREE, first)] != COPY and status[(THREE, second)] == COPY
    assert {f: c.copies for f, c in selection.counts.items()} == {THREE: 1, TWO: 0, HEAD_ON: 1}
    rows = read_rows_of(settings)
    assert len({r.source_sha256 for r in rows}) == len(rows) == len(clips)


def read_rows_of(settings: Settings) -> list[IdphRow]:
    path = settings.paths.raw_dir / NAME / "selection" / "manifest.csv"
    return parse_rows(path.read_text(encoding="utf-8"), str(path), IdphRow)


@pytest.mark.parametrize(
    "broken",
    [lambda times: times[:-1], lambda times: [times[0], *times[:-1]]],
    ids=["fewer_frames_than_listed", "times_that_do_not_increase"],
)
@pytest.mark.usefixtures("archive")
def test_a_video_whose_frames_cannot_be_timed_gives_way_to_the_next(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    broken: Callable[[list[float]], list[float]],
) -> None:
    read = _idph_selection.frame_times_ms
    first = min(SECONDS, key=lambda stem: order_key(TWO, f"{stem}.mp4"))

    def times_of(path: Path) -> list[float]:
        times = read(path)
        return broken(times) if path.parent.parent.name == TWO and path.stem == first else times

    monkeypatch.setattr(_idph_selection, "frame_times_ms", times_of)
    fetched(settings)
    mine = [c for c in stored_selection(settings).candidates if c.family == TWO]
    status = {c.file: c.status for c in mine}
    assert status[f"{first}.mp4"] == FAILED
    assert sum(s == TAKEN for s in status.values()) == 2


def test_without_the_extracted_archive_the_fetch_prints_the_download(settings: Settings) -> None:
    with pytest.raises(UsageError, match=r"(?s)curl -L --fail .*sha256sum -c -.*tar -xzf"):
        fetched(settings)


@pytest.mark.usefixtures("archive")
def test_a_kept_archive_must_hash_to_its_pin(settings: Settings) -> None:
    (settings.paths.raw_dir / NAME / "collision.tar.gz").write_bytes(b"not the archive")
    with pytest.raises(ConfigError, match="archive_sha256 pins"):
        fetched(settings)


@pytest.mark.usefixtures("archive")
def test_without_the_kept_archive_no_selection_is_made(settings: Settings) -> None:
    """The extracted files alone do not show they come from the pinned archive."""
    (settings.paths.raw_dir / NAME / "collision.tar.gz").unlink()
    with pytest.raises(MissingInputError, match=r"collision\.tar\.gz is missing"):
        fetched(settings)
    assert not (settings.paths.raw_dir / NAME / "selection").exists()


def test_each_output_frame_is_the_source_frame_nearest_in_time() -> None:
    jitter = np.random.default_rng(0).uniform(-0.4, 0.4, 2400)
    times = (np.arange(2400) + jitter) * 1000 / SOURCE_FPS + 17.0
    picks = resampled(times.tolist(), 30.0, 10.0)
    seconds = (times - times[0]) / 1000
    assert len(picks) == 300
    for k, pick in enumerate(picks):
        gaps = np.abs(seconds - k / 30)
        assert gaps[pick] == gaps.min()
    assert list(resampled([0.0, 10.0, 30.0], 50.0, 10.0)) == [0, 1]
    with pytest.raises(ValueError, match="do not increase"):
        resampled([0.0, 5.0, 5.0], 30.0, 10.0)


def test_a_clip_longer_than_max_seconds_keeps_its_first_max_seconds() -> None:
    times = [i * 1000 / SOURCE_FPS for i in range(int(12 * SOURCE_FPS))]
    picks = resampled(times, 30.0, 10.0)
    assert len(picks) == 300 and picks[-1] == 299 * 8


def test_the_transcode_keeps_the_picked_source_frames_exactly(tmp_path: Path) -> None:
    source, target = tmp_path / "source.mp4", tmp_path / "clip.avi"
    write_video(source, 0.5)
    picks = [0, 8, 16, 16, 40, 119]
    transcode(source, target, picks, 30.0)
    expected = np.stack(list(picked_frames(source, picks)))
    capture = cv2.VideoCapture(str(target))
    written = []
    while (frame := capture.read())[0]:
        written.append(cv2.cvtColor(frame[1], cv2.COLOR_BGR2RGB))
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(30.0)
    assert np.array_equal(np.stack(written), expected)


def test_the_set_is_sealed_whole_and_kept_out_of_a_null(
    unpinned: Path, environ: dict[str, str], archive_in: Callable[[Settings], Path]
) -> None:
    options = GlobalOptions(unpinned, overrides=OVERRIDES)
    context = AppContext(Invocation(("physverify",), environ), options)
    archive_in(context.settings)
    source = fetched(context.settings)
    looks = looks_of([NAME], lambda name: source, context.settings.sections)
    assert looks == {NAME: f"{NAME}@{source.content_version()}"}
    with pytest.raises(UsageError, match=f"sealed: {NAME}"):
        refuse_sealed_null(context, [NAME], err=lambda line: None)


@pytest.fixture
def archive_in() -> Callable[[Settings], Path]:
    """The archive of ``archive`` under any settings' raw directory, with the test quotas."""

    def build(settings: Settings) -> Path:
        root = settings.paths.raw_dir / NAME
        for family in (TWO, THREE, HEAD_ON):
            write_video(videos_of(root, family) / "IMG_0001.mp4", 2.1)
        kept_archive(root)
        return root

    return build
