"""``idph_collision``: third-party real footage of steel balls colliding on a rail (a set of
``datasets._idph_dataset``), a sealed real control of the second run. It was chosen from the
archive's videos before any of them passed through the verifier, and it is looked at once."""

from __future__ import annotations

from typing import ClassVar

from physverify.datasets._idph_dataset import IdphDataset


class IdphCollisionDataset(IdphDataset):
    name: ClassVar[str] = "idph_collision"


PLUGINS = (IdphCollisionDataset,)
