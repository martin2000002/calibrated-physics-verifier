"""``own_real``: own real footage, clean clips (nothing perturbed) recorded with a still camera.

One recording batch per ``version``: ``<paths.raw_dir>/<root>/<version>/<manifest>`` is a CSV
whose header names exactly the columns of ``datasets._manifest_csv`` (``clip_id``, ``file``,
``sha256``, ``scenario``, ``fps``, ``queries``, ``notes``) and these, one row per clip:

- ``view``: the camera position; ``take``: the take number (>= 1), one row per scenario, view
  and take.

``sha256`` is each video's ``sha256sum``, and a video that no longer matches it is refused when the
clips are listed. A look at the batch names ``own_real@<version>`` in the sealed ledger, and a batch
is declared a development set as ``own_real@<version>`` in ``calibration.development_sets``. The
manifest's sha256 enters the stage cache identity, and ``manifest_sha256`` pins it when set. There
is no ground truth and nothing to download.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

from pydantic import Field

from physverify.config.models import validated
from physverify.core.errors import UsageError
from physverify.datasets._layout import resolve_data_path
from physverify.datasets._manifest_csv import (
    ManifestDataset,
    ManifestRow,
    ManifestSettings,
    columns,
)

if TYPE_CHECKING:
    from physverify.config.models import Settings

SECTION: Final = "own_real"


class OwnRealSettings(ManifestSettings):
    root: str = Field(min_length=1)
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class OwnRealRow(ManifestRow):
    view: str = Field(min_length=1)
    take: int = Field(ge=1)

    def unique(self) -> dict[str, str]:
        return {"scenario/view/take": f"{self.scenario}/{self.view}/{self.take}"}


COLUMNS: Final = columns(OwnRealRow)


class OwnRealDataset(ManifestDataset):
    name: ClassVar[str] = "own_real"
    ROW: ClassVar[type[ManifestRow]] = OwnRealRow

    def __init__(self, settings: Settings) -> None:
        self._s = settings.section(SECTION, OwnRealSettings)
        batch = resolve_data_path(self._s.root, settings.paths.raw_dir) / self._s.version
        super().__init__(settings, self._s, batch)

    def fetch(self, subset: str | None, dest: Path) -> None:
        raise UsageError(
            f"{self.name} is recorded by hand: copy the clips into {self._batch} with a "
            f"{self._s.manifest} (columns: {', '.join(COLUMNS)})"
        )

    def content_version(self) -> str:
        return self._s.version

    def label(self) -> str:
        return f"{self.name}@{self._s.version}"

    @classmethod
    def sealed_version(cls, sections: Mapping[str, Any]) -> str:
        return validated(OwnRealSettings, sections.get(SECTION, {}), SECTION).version


PLUGINS = (OwnRealDataset,)
