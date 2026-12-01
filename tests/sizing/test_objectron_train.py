"""``objectron_train``: the ``objectron_static`` rule on the train split, under its own name,
section and raw directory; a selection of another split is never read as its clips."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from settings_factory import SettingsFactory

from physverify.app.plugins import PLUGIN_KINDS
from physverify.config.models import Settings
from physverify.core.errors import ConfigError, UsageError
from physverify.datasets._objectron_selection import read_selection
from physverify.datasets._objectron_static import SELECTION_FILE, ObjectronStaticDataset
from physverify.datasets.objectron_train import ObjectronTrainDataset
from physverify.sizing import objectron
from physverify.sizing.settings import sizing_settings

from .test_objectron_static import (
    CLASSES,
    PER_CLASS,
    SMALL,
    FakeBucket,
    FakeDecoder,
    FakeReader,
    ids_of,
    mov_name,
)
from .test_objectron_static import decoder as decoder
from .test_objectron_static import fetch as fetch_static
from .test_objectron_static import make as make

OVERRIDES = (
    f"objectron_train.per_class={PER_CLASS}",
    f"objectron_train.max_video_mb={SMALL * 2 / 1e6}",
)


@pytest.fixture
def train_settings(make: Callable[..., Settings]) -> Settings:
    return make(*OVERRIDES)


def bucket_of(split: str) -> FakeBucket:
    return FakeBucket(
        {mov_name(v): v.encode().ljust(SMALL, b"-") for c in CLASSES for v in ids_of(c, split)}
    )


def fetch_train(settings: Settings, decoder: FakeDecoder) -> Path:
    dest = settings.paths.raw_dir / "objectron_train"
    dataset = ObjectronTrainDataset(
        settings, client=bucket_of("train"), reader=FakeReader(), decoder=decoder
    )
    dataset.fetch("full", dest)
    return dest


def test_the_plugin_is_registered_and_reads_only_the_train_split(
    make: Callable[..., Settings],
) -> None:
    assert PLUGIN_KINDS["datasets"]()["objectron_train"] is ObjectronTrainDataset
    with pytest.raises(ConfigError, match="sealed objectron_static population"):
        ObjectronTrainDataset(make(*OVERRIDES, "objectron_train.split=test"))


def test_fetch_draws_train_videos_into_its_own_root(
    train_settings: Settings, decoder: FakeDecoder
) -> None:
    dest = fetch_train(train_settings, decoder)
    chosen = read_selection(dest / SELECTION_FILE)
    assert chosen is not None and chosen.split == "train"
    assert all("/batch-2/" in c.video_id for c in chosen.clips)
    sizing = sizing_settings(train_settings)
    refs = {c: [objectron.VideoRef(v) for v in ids_of(c, "train")] for c in CLASSES}
    fitted = {r.video_id for c in CLASSES for r in objectron.select(refs[c], c, 2, sizing.seed)}
    assert fitted <= set(chosen.excluded)
    assert not (train_settings.paths.raw_dir / "objectron_static").exists()
    clips = ObjectronTrainDataset(train_settings).clips("full")
    assert len(clips) == PER_CLASS * len(CLASSES)
    assert {c.dataset for c in clips} == {"objectron_train"}


def test_a_selection_of_another_split_is_never_read(
    make: Callable[..., Settings], train_settings: Settings, decoder: FakeDecoder
) -> None:
    """The sealed test selection copied under objectron_train, and a train selection read without
    the train split configured, are both refused."""
    sealed = fetch_static(make(), bucket_of("test"), decoder)
    copied = train_settings.paths.raw_dir / "objectron_train"
    shutil.copytree(sealed, copied)
    with pytest.raises(UsageError, match="of the test split, this configuration reads train"):
        ObjectronTrainDataset(train_settings).clips()
    shutil.rmtree(sealed)
    dry = make(env={"PHYSVERIFY__OBJECTRON_STATIC__SPLIT": "train"})
    fetch_static(dry, bucket_of("train"), decoder)
    assert len(ObjectronStaticDataset(dry).clips()) == PER_CLASS * len(CLASSES)
    with pytest.raises(UsageError, match="of the train split, this configuration reads test"):
        ObjectronStaticDataset(make()).clips()


def test_the_committed_rule_draws_six_train_videos_per_class_disjoint_from_test(
    make: Callable[..., Settings], make_settings: SettingsFactory, decoder: FakeDecoder
) -> None:
    """Seed 1, six per class over the nine size classes: the 54 clips of the development set."""
    classes = sizing_settings(make_settings()).classes
    settings = make(f"sizing.classes={list(classes)}", OVERRIDES[1])
    both = {
        mov_name(v): v.encode().ljust(SMALL, b"-")
        for c in classes
        for split in ("train", "test")
        for v in ids_of(c, split)
    }
    dest = settings.paths.raw_dir / "objectron_train"
    dataset = ObjectronTrainDataset(
        settings, client=FakeBucket(both), reader=FakeReader(), decoder=decoder
    )
    dataset.fetch("full", dest)
    chosen = read_selection(dest / SELECTION_FILE)
    assert chosen is not None and (chosen.seed, chosen.per_class) == (1, 6)
    ids = {c.video_id for c in chosen.clips}
    assert len(ids) == len(chosen.clips) == 54 == 6 * len(classes)
    assert not ids & {v for c in classes for v in ids_of(c, "test")}
