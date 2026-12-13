"""A set of the Idphilosea collision archive (Idphilosea/Physical_Video_Dataset,
``collision/scenes``, at a pinned revision): still camera, clean clips only, selected and resampled
by ``datasets._idph_selection``. A subclass names the set; its section has the set's name.

The archive is downloaded, kept and extracted by hand under ``<paths.raw_dir>/<archive_dir>`` (the
set's own directory by default; the ``fetch`` refusal prints the commands). ``fetch`` then makes
the set's selection once: the taken clips under ``<selection>/clips``, every examined candidate and
its status in ``<selection>/selection.json``, the manifest, whose columns are those of
``datasets._manifest_csv`` plus ``source`` (the original video) and ``source_sha256``, and the
fetch manifest. A made selection is never replaced. A section with ``held_out`` takes the archive,
its extraction directory, the technical filter and the seen stems (``INHERITED``) from that set's
section, leaves the videos of that set's selection out of its own, and listing its clips refuses
one they share. The scene of a clip is its scene family, and its detection queries are the
family's. There is no ground truth.

The content version is the revision and the manifest's sha256 (12 hex digits each), so a look
names ``<set>@<revision>-<manifest>``. The full manifest sha256 enters the stage cache identity,
and ``manifest_sha256`` pins it when set.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from physverify.config.models import validated
from physverify.core.atomic import write_text_atomic
from physverify.core.digests import bytes_sha256, file_sha256
from physverify.core.download import MANIFEST_FILE, FetchedFile, FetchManifest, write_manifest
from physverify.core.errors import ConfigError, MissingInputError, UsageError
from physverify.core.log import get_logger
from physverify.datasets._idph_selection import (
    IdphCandidate,
    IdphRow,
    IdphSelection,
    IdphSettings,
    catalog,
    family_counts,
    select_family,
)
from physverify.datasets._manifest_csv import (
    SUBSETS,
    ManifestDataset,
    ManifestRow,
    parse_rows,
    write_rows,
)
from physverify.schema.clip import ClipManifest

if TYPE_CHECKING:
    from physverify.config.models import Settings

SELECTION_FILE: Final = "selection.json"
SHOWN: Final = 12
INHERITED: Final = (
    "repo_url",
    "revision",
    "archive",
    "archive_sha256",
    "license",
    "source",
    "min_height",
    "min_seconds",
    "max_seconds",
    "fps",
    "seen",
)

log = get_logger("datasets.idph")


def idph_settings(settings: Settings, name: str) -> IdphSettings:
    """Section ``name``, with the ``INHERITED`` keys of its ``held_out`` set's section."""
    own = dict(settings.sections.get(name, {}))
    held = own.get("held_out")
    if isinstance(held, str):
        base = settings.sections.get(held, {})
        shared = {key: base[key] for key in INHERITED if key in base}
        own = {**shared, "archive_dir": base.get("archive_dir") or held, **own}
    return validated(IdphSettings, own, name)


class IdphDataset(ManifestDataset):
    name: ClassVar[str]
    ROW: ClassVar[type[ManifestRow]] = IdphRow

    def __init__(self, settings: Settings) -> None:
        self._s = idph_settings(settings, self.name)
        self._settings = settings
        self._raw = settings.paths.raw_dir
        super().__init__(settings, self._s, self._raw / self.name / self._s.selection)

    def content_version(self) -> str:
        return f"{self._s.revision[:SHOWN]}-{self.manifest_sha256()[:SHOWN]}"

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        found = super().clips(subset)
        self._refuse_shared()
        return found

    def fetch(self, subset: str | None, dest: Path) -> None:
        """Make the selection from the extracted archive, once, under ``dest``."""
        if subset not in (None, *SUBSETS):
            raise UsageError(f"unknown {self.name} subset {subset!r}; known: {list(SUBSETS)}")
        out = dest / self._s.selection
        if (out / self._s.manifest).is_file():
            self._refuse_other_rule(out)
            log.info("%s: the selection under %s is already made", self.name, out)
            return
        archive = self._archive_dir(dest)
        if not (archive / self._s.source).is_dir():
            raise UsageError(self._recipe(archive))
        self._check_archive(archive)
        held = self._held_out_digests()
        found = catalog(self._s, archive)
        rows: list[IdphRow] = []
        examined: list[IdphCandidate] = []
        for family in sorted(self._s.families):
            chosen = select_family(self._s, archive, out, family, found, held, log.warning)
            rows += chosen.rows
            examined += chosen.candidates
        selection = IdphSelection(
            revision=self._s.revision,
            rule=self._s.rule(),
            counts=family_counts(examined),
            candidates=tuple(examined),
        )
        write_text_atomic(out / SELECTION_FILE, selection.model_dump_json(indent=1) + "\n")
        write_rows(out / self._s.manifest, rows)
        self._write_fetch_manifest(dest, subset, rows)

    def _archive_dir(self, dest: Path) -> Path:
        return dest if self._s.archive_dir is None else self._raw / self._s.archive_dir

    def _held_out_digests(self) -> frozenset[str]:
        """The source sha256 of the held-out set's selected videos (none without one)."""
        held = self._s.held_out
        if held is None:
            return frozenset()
        other = idph_settings(self._settings, held)
        path = self._raw / held / other.selection / other.manifest
        if not path.is_file():
            raise MissingInputError(
                f"{path} is missing: {self.name} leaves out the videos of {held}'s selection, "
                f"so that selection comes first"
            )
        data = path.read_bytes()
        sha = bytes_sha256(data)
        if other.manifest_sha256 is not None and sha != other.manifest_sha256:
            raise ConfigError(f"{path} has sha256 {sha}; [{held}] manifest_sha256 pins another")
        rows = parse_rows(data.decode("utf-8"), str(path), IdphRow)
        return frozenset(row.source_sha256 for row in rows)

    def _refuse_shared(self) -> None:
        held = self._held_out_digests()
        if not held:
            return
        rows = parse_rows(self._pinned()[1], str(self.manifest_path), IdphRow)
        shared = sorted(row.clip_id for row in rows if row.source_sha256 in held)
        if shared:
            raise ConfigError(f"{self.name} shares the videos of {shared} with {self._s.held_out}")

    def _write_fetch_manifest(
        self, dest: Path, subset: str | None, rows: Sequence[IdphRow]
    ) -> None:
        """What ``download fetch`` reports: every file of the selection with its sha256."""
        out = dest / self._s.selection
        paths = [out / SELECTION_FILE, out / self._s.manifest, *(out / r.file for r in rows)]
        files = tuple(
            FetchedFile(
                relative=str(p.relative_to(dest)), size=p.stat().st_size, sha256=file_sha256(p)
            )
            for p in paths
        )
        write_manifest(
            dest / MANIFEST_FILE,
            FetchManifest(
                dataset=self.name,
                source=self._s.repo_url,
                revision=self._s.revision,
                license=self._s.license,
                subset=subset or SUBSETS[-1],
                fetched_utc=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                files=files,
                clips=tuple(r.clip_id for r in rows),
            ),
        )

    def _refuse_other_rule(self, out: Path) -> None:
        path = out / SELECTION_FILE
        if not path.is_file():
            raise MissingInputError(f"{path} is missing beside the manifest of {self.name}")
        stored = IdphSelection.model_validate_json(path.read_text(encoding="utf-8"))
        if (stored.revision, stored.rule) != (self._s.revision, self._s.rule()):
            raise UsageError(
                f"{self.name}: the selection under {out} was made with another revision or "
                "rule; a selection is fixed once made"
            )

    def _check_archive(self, archive_dir: Path) -> None:
        """The downloaded archive, kept beside the extracted files, must hash to the pin,
        because the selection is made only from files of the pinned archive."""
        archive = archive_dir / Path(self._s.archive).name
        if not archive.is_file():
            raise MissingInputError(
                f"{archive} is missing: the selection is made only beside the archive it was "
                f"extracted from, whose sha256 [{self.name}] archive_sha256 pins"
            )
        found = file_sha256(archive)
        if found != self._s.archive_sha256:
            raise ConfigError(
                f"{archive} has sha256 {found}; [{self.name}] archive_sha256 pins "
                f"{self._s.archive_sha256}"
            )

    def _recipe(self, archive_dir: Path) -> str:
        s = self._s
        url = f"{s.repo_url}/resolve/{s.revision}/{s.archive}"
        name = Path(s.archive).name
        return "\n".join(
            (
                f"{archive_dir / s.source} is missing: download and extract the archive first:",
                f"  cd {archive_dir}",
                f"  curl -L --fail -o {name} {url}",
                f'  echo "{s.archive_sha256}  {name}" | sha256sum -c -',
                f"  tar -xzf {name} --wildcards '{s.source}/*/video/*.mp4'",
                f"then run `physverify download fetch {self.name}` again",
            )
        )
