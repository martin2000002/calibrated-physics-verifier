"""``objectron_train``: the ``objectron_static`` selection rule on the official ``train`` split, a
development real set of still objects. Its own name, section and raw directory keep it apart from
the sealed control (the ``test`` split): its clips, looks and stage cache never mix with those."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final

from physverify.core.errors import ConfigError
from physverify.datasets._objectron_static import ObjectronStaticDataset, ObjectronStaticSettings
from physverify.sizing.objectron_draws import TRAIN

if TYPE_CHECKING:
    from physverify.config.models import Settings

SECTION: Final = "objectron_train"


class ObjectronTrainDataset(ObjectronStaticDataset):
    name: ClassVar[str] = "objectron_train"

    def settings_of(self, settings: Settings) -> ObjectronStaticSettings:
        found = settings.section(SECTION, ObjectronStaticSettings)
        if found.split != TRAIN:
            raise ConfigError(
                f"[{SECTION}] split must be {TRAIN!r}: the test split is the sealed "
                "objectron_static population"
            )
        return found


PLUGINS = (ObjectronTrainDataset,)
