"""Clean real clips listed by a manifest CSV, one row per clip, each video pinned by its sha256.

Every manifest has the columns of ``ManifestRow`` and the dataset's own (its row model):

- ``clip_id``: the clip's id, unique in the manifest;
- ``file``: its video, relative to the manifest's directory (or absolute);
- ``sha256``: the video file's sha256 (``sha256sum <file>``), checked whenever the clips are
  listed: a file that does not match is refused;
- ``scenario``: the physical setup filmed, the clip's scene (the unit of a scene bootstrap);
- ``fps``: the capture rate in frames per second of real time, empty for the container's rate;
- ``queries``: the objects to detect, ``;``-separated, each ``phrase`` or ``phrase:count``;
- ``notes``: free text, not read.

The manifest's sha256 enters the stage cache identity and ``manifest_sha256`` pins it when set.
Together with the per-video sha256, a pinned manifest pins the content of every video. The rows
are parsed from the same bytes that were hashed. There is no ground truth.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Final

from pydantic import BeforeValidator, Field

from physverify.config.models import validated
from physverify.core.atomic import write_text_atomic
from physverify.core.digests import SHA256_PATTERN, bytes_sha256, file_sha256, text_sha256
from physverify.core.errors import ConfigError, MissingInputError, UsageError
from physverify.core.local_manifest import QueryEntry, to_queries
from physverify.core.models import FrozenModel
from physverify.core.video import Mp4VideoSource
from physverify.datasets._base import GroundTruthStore, VideoSource
from physverify.datasets._kubric_synthetic import content_identity
from physverify.datasets._layout import relative_to_data, resolve_data_path
from physverify.schema.clip import ClipManifest, Split, TimeSource

if TYPE_CHECKING:
    from physverify.config.models import Settings

SUBSETS: Final = ("local", "full")
QUERY_SEPARATOR: Final = ";"
COUNT_SEPARATOR: Final = ":"


class ManifestSettings(FrozenModel):
    manifest: str = Field(min_length=1)
    license: str
    manifest_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)


def _none_if_empty(value: object) -> object:
    return None if value == "" else value


def query_entries(value: object) -> object:
    """``red ball:1;block`` -> the entries ``red ball`` (one expected) and ``block``."""
    if not isinstance(value, str):
        return value
    entries = []
    for part in value.split(QUERY_SEPARATOR):
        phrase, _, count = part.partition(COUNT_SEPARATOR)
        if phrase.strip() or count.strip():
            entries.append({"phrase": phrase.strip(), "expected_count": count.strip() or None})
    return entries


Queries = Annotated[tuple[QueryEntry, ...], BeforeValidator(query_entries)]


def query_cell(queries: Sequence[QueryEntry]) -> str:
    """The manifest cell of ``queries``, read back by ``query_entries``."""
    return QUERY_SEPARATOR.join(
        q.phrase if q.expected_count is None else f"{q.phrase}{COUNT_SEPARATOR}{q.expected_count}"
        for q in queries
    )


class ManifestRow(FrozenModel):
    clip_id: str = Field(min_length=1)
    file: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    scenario: str = Field(min_length=1)
    fps: Annotated[float | None, BeforeValidator(_none_if_empty)] = Field(default=None, gt=0)
    queries: Queries = ()
    notes: str = ""

    def unique(self) -> dict[str, str]:
        """``{what: key}`` of the keys no two rows may share besides the clip id."""
        return {}

    def cells(self) -> dict[str, str]:
        """The row as manifest cells."""
        cells = {name: "" if value is None else str(value) for name, value in self}
        return cells | {"queries": query_cell(self.queries)}


def columns[R: ManifestRow](row: type[R]) -> tuple[str, ...]:
    return tuple(row.model_fields)


def parse_rows[R: ManifestRow](text: str, source: str, row: type[R]) -> list[R]:
    """The rows of manifest ``text`` (named ``source`` in errors), refused (``ConfigError``) on a
    header other than ``row``'s columns, an invalid cell, or a clip id or other unique key that
    repeats."""
    expected = columns(row)
    reader = csv.DictReader(io.StringIO(text, newline=""), skipinitialspace=True)
    if sorted(reader.fieldnames or ()) != sorted(expected):
        raise ConfigError(
            f"{source}: the header must name {list(expected)}, not {reader.fieldnames}"
        )
    name = Path(source).name
    rows = [validated(row, raw, f"{name} row {index}") for index, raw in enumerate(reader, 1)]
    _refuse_repeats(source, "clip ids", [r.clip_id for r in rows])
    for what in rows[0].unique() if rows else ():
        _refuse_repeats(source, what, [r.unique()[what] for r in rows])
    return rows


def write_rows(path: Path, rows: Sequence[ManifestRow]) -> str:
    """Write the manifest of ``rows`` (all of one row model) atomically; returns its sha256."""
    if not rows:
        raise ValueError("a manifest lists at least one clip")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns(type(rows[0])), lineterminator="\n")
    writer.writeheader()
    writer.writerows(row.cells() for row in rows)
    text = buffer.getvalue()
    write_text_atomic(path, text)
    return text_sha256(text)


def _refuse_repeats(source: str, what: str, keys: Sequence[str]) -> None:
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ConfigError(f"{source}: repeated {what} {repeated}")


class ManifestDataset:
    """The clips of the manifest ``manifest`` in ``batch``, rows read as ``ROW``. A subclass
    names itself, builds its settings and batch directory, and says how its content is
    versioned and fetched."""

    name: ClassVar[str]
    ROW: ClassVar[type[ManifestRow]]

    def __init__(self, settings: Settings, listing: ManifestSettings, batch: Path) -> None:
        self._listing = listing
        self._batch = batch
        self._data_dir = settings.paths.data_dir
        self._max_frame_bytes = settings.runtime.max_frame_bytes

    @property
    def manifest_path(self) -> Path:
        return self._batch / self._listing.manifest

    def manifest_sha256(self) -> str:
        """The manifest's sha256, refused when ``manifest_sha256`` pins another one."""
        return self._pinned()[0]

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        """Every clip of the manifest, each video checked against its sha256 (``local`` and
        ``full`` are the same clips)."""
        if subset not in (None, *SUBSETS):
            raise UsageError(f"unknown {self.name} subset {subset!r}; known: {list(SUBSETS)}")
        _, text = self._pinned()
        rows = parse_rows(text, str(self.manifest_path), self.ROW)
        return [self._manifest(row) for row in rows]

    def video(self, clip: ClipManifest) -> VideoSource:
        path = resolve_data_path(clip.video_path, self._data_dir)
        return Mp4VideoSource(path, self._max_frame_bytes, real_fps=clip.real_fps)

    def ground_truth(self, clip: ClipManifest) -> GroundTruthStore | None:
        return None

    def content_version(self) -> str:
        raise NotImplementedError

    def label(self) -> str:
        """How messages name the manifest's clips."""
        return self.name

    def cache_identity(self) -> str:
        return content_identity(self.content_version(), self.manifest_sha256())

    def _pinned(self) -> tuple[str, str]:
        """The manifest's sha256 and text, read once; refused when ``manifest_sha256`` pins
        another sha256."""
        path = self.manifest_path
        if not path.is_file():
            raise MissingInputError(
                f"no {self._listing.manifest} in {self._batch}: it lists the clips of "
                f"{self.label()}"
            )
        data = path.read_bytes()
        found = bytes_sha256(data)
        pinned = self._listing.manifest_sha256
        if pinned is not None and found != pinned:
            raise ConfigError(
                f"{path} has sha256 {found}; [{self.name}] manifest_sha256 pins {pinned}"
            )
        return found, data.decode("utf-8")

    def _manifest(self, row: ManifestRow) -> ClipManifest:
        path = self._batch / row.file
        if not path.is_file():
            raise MissingInputError(f"{path}: the video of clip {row.clip_id} is missing")
        found = file_sha256(path)
        if found != row.sha256:
            raise ConfigError(
                f"{path} has sha256 {found}; the manifest lists {row.sha256} for {row.clip_id}"
            )
        source = Mp4VideoSource(path, self._max_frame_bytes)
        if source.n_frames < 1:
            raise MissingInputError(f"{path}: no decodable frame")
        container_fps = source.real_fps
        if row.fps is None and not container_fps > 0:
            raise ConfigError(f"{path}: the container declares no frame rate; set its fps")
        real_fps = container_fps if row.fps is None else row.fps
        width, height = source.native_size
        return ClipManifest(
            dataset=self.name,
            clip_id=row.clip_id,
            split=Split.EVAL,
            video_path=relative_to_data(path, self._data_dir),
            n_frames=source.n_frames,
            width=width,
            height=height,
            container_fps=container_fps if container_fps > 0 else real_fps,
            seconds_per_frame=1.0 / real_fps,
            time_source=TimeSource.CONTAINER_FPS if row.fps is None else TimeSource.DECLARED,
            object_queries=to_queries(list(row.queries)),
            scene_id=row.scenario,
            license=self._listing.license,
        )
