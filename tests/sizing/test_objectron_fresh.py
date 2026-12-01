"""``objectron_fresh``: the ``objectron_static`` rule with its own seed on the test split, leaving
out every candidate the sealed control's rule examines (replayed, and read from its pinned
``selection.json``, which the draw needs), under its own name, section and raw directory."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from settings_factory import SettingsFactory

from physverify.app.plugins import PLUGIN_KINDS
from physverify.config.models import Settings
from physverify.core.digests import file_sha256
from physverify.core.errors import ConfigError, MissingInputError
from physverify.datasets._objectron_selection import StaticSelection, read_selection
from physverify.datasets._objectron_static import SELECTION_FILE, ObjectronStaticDataset
from physverify.datasets.objectron_fresh import ObjectronFreshDataset
from physverify.sizing.settings import sizing_settings

from .test_objectron_static import (
    CLASSES,
    PER_CLASS,
    SMALL,
    FakeBucket,
    FakeDecoder,
    FakeReader,
    mov_name,
)
from .test_objectron_static import decoder as decoder
from .test_objectron_static import make as make

VIDEOS = 20
SEALED, FRESH = "objectron_static", "objectron_fresh"
FITS_MB = 1e-4
"""Every fabricated MOV (its id padded to ``SMALL`` bytes) fits."""
OVERRIDES = (
    f"{SEALED}.max_video_mb={FITS_MB}",
    f"{FRESH}.max_video_mb={FITS_MB}",
    f"{FRESH}.per_class={PER_CLASS}",
)


def wide_ids(label: str, split: str) -> list[str]:
    batch = 1 if split == "test" else 2
    return [f"{label}/batch-{batch}/{i}" for i in range(VIDEOS)]


class WideReader(FakeReader):
    """Official indices of ``VIDEOS`` videos per class and split."""

    def read_text(self, url: str) -> str:
        self.reads.append(url)
        label, split = url.rsplit("/", 1)[-1].split("_annotations_")
        return "\n".join(wide_ids(label, split)) + "\n"


def bucket_of(classes: tuple[str, ...]) -> FakeBucket:
    return FakeBucket(
        {
            mov_name(v): v.encode().ljust(SMALL, b"-")
            for c in classes
            for split in ("train", "test")
            for v in wide_ids(c, split)
        }
    )


def fetch(cls: type[ObjectronStaticDataset], settings: Settings, bucket: FakeBucket) -> Path:
    dest = settings.paths.raw_dir / cls.name
    cls(settings, client=bucket, reader=WideReader(), decoder=FakeDecoder()).fetch("full", dest)
    return dest


def selection_of(dest: Path) -> StaticSelection:
    chosen = read_selection(dest / SELECTION_FILE)
    assert chosen is not None
    return chosen


def ids_of(chosen: StaticSelection) -> set[str]:
    return {c.video_id for c in chosen.clips}


def pinned(make: Callable[..., Settings], sealed: Path, *extra: str) -> Settings:
    sha = file_sha256(sealed / SELECTION_FILE)
    return make(*OVERRIDES, f'{FRESH}.sealed_selection_sha256="{sha}"', *extra)


def test_the_plugin_is_registered_and_reads_only_the_test_split(
    make: Callable[..., Settings],
) -> None:
    assert PLUGIN_KINDS["datasets"]()[FRESH] is ObjectronFreshDataset
    with pytest.raises(ConfigError, match="it samples the test split"):
        ObjectronFreshDataset(make(*OVERRIDES, f'{FRESH}.split="train"'))


def test_the_fresh_draw_leaves_out_the_sealed_selection_and_the_estimator_looks(
    make: Callable[..., Settings],
) -> None:
    bucket = bucket_of(CLASSES)
    sealed_dir = fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket)
    sealed = selection_of(sealed_dir)
    dest = fetch(ObjectronFreshDataset, pinned(make, sealed_dir), bucket)
    fresh = selection_of(dest)
    assert fresh.split == "test" and fresh.seed == 3082303995
    assert len(fresh.clips) == PER_CLASS * len(CLASSES)
    assert not ids_of(fresh) & {c.video_id for c in sealed.candidates}
    assert set(sealed.excluded) | ids_of(sealed) <= set(fresh.excluded)
    own = f'{FRESH}.selection_sha256="{file_sha256(dest / SELECTION_FILE)}"'
    listed = ObjectronFreshDataset(pinned(make, sealed_dir, own)).clips()
    assert {c.dataset for c in listed} == {FRESH}


def test_without_the_stored_sealed_selection_the_fresh_draw_is_refused(
    make: Callable[..., Settings],
) -> None:
    bucket = bucket_of(CLASSES)
    sealed_dir = fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket)
    settings = pinned(make, sealed_dir)
    shutil.rmtree(sealed_dir)
    with pytest.raises(MissingInputError, match="a failed sealed download cannot be replayed"):
        fetch(ObjectronFreshDataset, settings, bucket)
    assert not (settings.paths.raw_dir / FRESH / SELECTION_FILE).exists()


def test_the_replay_leaves_out_the_sealed_candidates_the_stored_selection_omits(
    make: Callable[..., Settings],
) -> None:
    """A pinned sealed selection listing no candidate: the replayed rule still leaves them out."""
    bucket = bucket_of(CLASSES)
    sealed_dir = fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket)
    sealed = selection_of(sealed_dir)
    stored = sealed_dir / SELECTION_FILE
    stored.write_text(sealed.model_copy(update={"candidates": ()}).model_dump_json(), "utf-8")
    fresh = selection_of(fetch(ObjectronFreshDataset, pinned(make, sealed_dir), bucket))
    assert {c.video_id for c in sealed.candidates} <= set(fresh.excluded)
    assert not ids_of(fresh) & ids_of(sealed)


def test_a_failed_sealed_download_is_left_out_through_the_stored_selection(
    make: Callable[..., Settings],
) -> None:
    """The sealed fetch lost a download and took the next video, which the replay cannot know:
    the stored selection's candidates are left out as well."""
    bucket = bucket_of(CLASSES)
    replay = selection_of(fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket))
    shutil.rmtree(make(*OVERRIDES).paths.raw_dir / SEALED)
    first_cup = next(c.video_id for c in replay.clips if c.label == "cup")
    bucket.corrupt.add(mov_name(first_cup))
    sealed_dir = fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket)
    bucket.corrupt.clear()
    sealed = selection_of(sealed_dir)
    late = ids_of(sealed) - ids_of(replay)
    assert late
    fresh = selection_of(fetch(ObjectronFreshDataset, pinned(make, sealed_dir), bucket))
    assert late <= set(fresh.excluded) and not ids_of(fresh) & ids_of(sealed)


def test_the_pins_of_the_sealed_and_the_fresh_selections_are_checked(
    make: Callable[..., Settings],
) -> None:
    bucket = bucket_of(CLASSES)
    sealed_dir = fetch(ObjectronStaticDataset, make(*OVERRIDES), bucket)
    with pytest.raises(ConfigError, match="sealed_selection_sha256 pins"):
        fetch(ObjectronFreshDataset, make(*OVERRIDES), bucket)
    dest = fetch(ObjectronFreshDataset, pinned(make, sealed_dir), bucket)
    own = file_sha256(dest / SELECTION_FILE)
    good = pinned(make, sealed_dir, f'{FRESH}.selection_sha256="{own}"')
    assert len(ObjectronFreshDataset(good).clips()) == PER_CLASS * len(CLASSES)
    other = pinned(make, sealed_dir, f'{FRESH}.selection_sha256="{"0" * 64}"')
    with pytest.raises(ConfigError, match="selection_sha256 pins"):
        ObjectronFreshDataset(other).clips()


def test_the_committed_rule_draws_54_test_videos_apart_from_the_sealed_and_train_sets(
    make: Callable[..., Settings], make_settings: SettingsFactory
) -> None:
    """Six per class over the nine size classes, the same ids on a second draw, none of the
    sealed control's and none of the train split's."""
    classes = tuple(sizing_settings(make_settings()).classes)
    committed = (f"sizing.classes={list(classes)}", f"{SEALED}.per_class=6")
    small = OVERRIDES[:2]
    bucket = bucket_of(classes)
    sealed_dir = fetch(ObjectronStaticDataset, make(*committed, *small), bucket)
    sha = file_sha256(sealed_dir / SELECTION_FILE)
    settings = make(*committed, *small, f'{FRESH}.sealed_selection_sha256="{sha}"')
    first = selection_of(fetch(ObjectronFreshDataset, settings, bucket))
    shutil.rmtree(settings.paths.raw_dir / FRESH)
    second = selection_of(fetch(ObjectronFreshDataset, settings, bucket))
    sealed = selection_of(sealed_dir)
    assert (first.seed, first.per_class, len(first.clips)) == (3082303995, 6, 54)
    assert len(sealed.clips) == 54 and not ids_of(first) & ids_of(sealed)
    assert ids_of(first) == ids_of(second)
    assert not ids_of(first) & {v for c in classes for v in wide_ids(c, "train")}
