"""``idph_dev``: a development set of the same collision archive as ``idph_collision`` (a set of
``datasets._idph_dataset``), its own selection order and none of the sealed set's videos, so the
real null can hold the collision domain without reading the sealed clips."""

from __future__ import annotations

from typing import ClassVar

from physverify.datasets._idph_dataset import IdphDataset


class IdphDevDataset(IdphDataset):
    name: ClassVar[str] = "idph_dev"


PLUGINS = (IdphDevDataset,)
