"""``objectron_fresh``: a second sealed sample of still Objectron test videos, the
``objectron_static`` selection rule with its own seed, name, section and raw directory, drawn
from the test videos the sealed control never examined.

Besides every video the size estimator looked at, the fresh draw leaves out every candidate the
sealed control's rule examines (``[objectron_static]`` seed, per-class count and size cap over the
same index and the same exclusions), replayed from the official index and the bucket listing. A
download that failed during the sealed fetch cannot be replayed, so the candidates of the sealed
``selection.json`` are left out too, and the draw needs that file (with the sha256 of the
``sealed_selection_sha256`` pin). ``selection_sha256``, once set, pins the fresh selection itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import Field

from physverify.core.digests import SHA256_PATTERN, file_sha256
from physverify.core.download import HttpClient
from physverify.core.errors import ConfigError, MissingInputError
from physverify.datasets._objectron_selection import ordered, read_selection
from physverify.datasets._objectron_static import (
    SECTION as SEALED_SECTION,
)
from physverify.datasets._objectron_static import (
    SELECTION_FILE,
    ObjectronStaticDataset,
    ObjectronStaticSettings,
    too_large,
)
from physverify.schema.clip import ClipManifest
from physverify.sizing import objectron, objectron_draws
from physverify.sizing.objectron_draws import TEST

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physverify.config.models import Settings

SECTION: Final = "objectron_fresh"


class ObjectronFreshSettings(ObjectronStaticSettings):
    sealed_selection_sha256: str = Field(pattern=SHA256_PATTERN)
    selection_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


class ObjectronFreshDataset(ObjectronStaticDataset):
    name: ClassVar[str] = "objectron_fresh"

    def settings_of(self, settings: Settings) -> ObjectronStaticSettings:
        return self._fresh_of(settings)

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        pinned = self._fresh_of(self._settings).selection_sha256
        _require_pin(self._root / SELECTION_FILE, pinned, "selection_sha256")
        return super().clips(subset)

    def _fresh_of(self, settings: Settings) -> ObjectronFreshSettings:
        found = settings.section(SECTION, ObjectronFreshSettings)
        if found.split != TEST:
            raise ConfigError(f"[{SECTION}] split must be {TEST!r}: it samples the test split")
        return found

    def _excluded(self, client: HttpClient, reader: objectron.PrefixReader) -> frozenset[str]:
        looked = super()._excluded(client, reader)
        return looked | self._sealed_examined(client, reader, looked) | self._sealed_stored()

    def _sealed_examined(
        self, client: HttpClient, reader: objectron.PrefixReader, looked: frozenset[str]
    ) -> frozenset[str]:
        """Every candidate the sealed rule examines, per class in its order, until it has taken
        its per-class count of listed videos within its size cap."""
        rule = self._settings.section(SEALED_SECTION, ObjectronStaticSettings)
        index = objectron_draws.official_split(self._settings, self._sizing, TEST, reader)
        examined: set[str] = set()
        for label in self._sizing.classes:
            taken = 0
            for ref in ordered(index[label], looked, rule.seed):
                if taken == rule.per_class:
                    break
                examined.add(ref.video_id)
                remote = self._remote_of(client, ref)
                if remote is not None and not too_large(remote, rule.max_video_mb):
                    taken += 1
        return frozenset(examined)

    def _sealed_stored(self) -> frozenset[str]:
        """The candidates of the sealed ``selection.json``, which must be present and pinned."""
        path = self._settings.paths.raw_dir / ObjectronStaticDataset.name / SELECTION_FILE
        pinned = self._fresh_of(self._settings).sealed_selection_sha256
        if not path.is_file():
            raise MissingInputError(
                f"{path} is missing: {self.name} leaves out the candidates of the sealed "
                "selection, and a failed sealed download cannot be replayed"
            )
        _require_pin(path, pinned, "sealed_selection_sha256")
        chosen = read_selection(path)
        return frozenset() if chosen is None else frozenset(c.video_id for c in chosen.candidates)


def _require_pin(path: Path, pinned: str | None, key: str) -> None:
    if pinned is None or not path.is_file():
        return
    found = file_sha256(path)
    if found != pinned:
        raise ConfigError(f"{path} has sha256 {found}; [{SECTION}] {key} pins {pinned}")


PLUGINS = (ObjectronFreshDataset,)
