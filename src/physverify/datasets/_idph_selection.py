"""The selection of the Idphilosea collision sets (``idph_collision``, ``idph_dev``): which clips
of the archive enter a set, and how each is resampled to a constant rate by its timestamps. The
rule reads container metadata, file hashes and frame timestamps only, and the resampling only
copies frames, so no clip passes through the verifier.

Rule, per scene family of the section's ``families`` (taken in name order):

1. candidates: every ``<source>/<family>/video/*.mp4``, ordered by
   ``sha256("<order_salt><family>/<file name>")``;
2. left out, in this order: a file whose stem is in ``seen`` (its frames were looked at while the
   set was chosen); a copy, a file whose content (sha256) is that of a file met before, in a
   family earlier by name or earlier in its own family's order, so each content belongs to the
   first family by name that has it and no two taken clips are the same video; one whose
   content is a clip of the ``held_out`` set's selection; one that does not decode, one less
   than ``min_height`` pixels high, one shorter than ``min_seconds`` (frame count over the
   container rate);
3. the first ``clips`` left are taken; one that decodes fewer frames than its container lists,
   or whose frame timestamps do not increase, gives its place to the next of the same order. A
   family with fewer takes them all and no other family makes up the difference.

Each taken clip is resampled to ``fps`` frames per second of real time: output frame ``k`` is the
source frame nearest in time to ``k / fps`` seconds after the first one (the earlier on a tie),
for ``k / fps`` up to the last source frame and below ``max_seconds`` (a longer clip keeps its
first ``max_seconds``). Frames keep their native size and are written losslessly (FFV1 in AVI,
the same bytes on every run), so the output frames are the source frames as decoded. There is no
audio.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from physverify.core.digests import SHA256_PATTERN, file_sha256, text_sha256
from physverify.core.errors import MissingInputError
from physverify.core.models import FrozenModel
from physverify.core.video import LOSSLESS_FOURCC, LOSSLESS_SUFFIX, Frames, video_writer
from physverify.datasets._manifest_csv import ManifestRow, ManifestSettings, Queries

VIDEO_DIR: Final = "video"
VIDEO_GLOB: Final = "*.mp4"
CLIPS_DIR: Final = "clips"
SEEN, COPY, HELD_OUT, UNDECODABLE = "seen", "copy", "held_out", "undecodable"
TOO_LOW, TOO_SHORT = "too_low", "too_short"
TAKEN, FAILED, UNUSED = "taken", "failed", "unused"
ID_SEPARATOR: Final = "__"
TIE_S: Final = 1e-9
"""Two source frames this close to equally near an output time are a tie (float rounding)."""


class FamilySpec(FrozenModel):
    clips: int = Field(ge=1)
    queries: Queries


class IdphRule(FrozenModel):
    min_height: int = Field(ge=1)
    min_seconds: float = Field(gt=0)
    max_seconds: float = Field(gt=0)
    fps: float = Field(gt=0)
    seen: tuple[str, ...]
    families: dict[str, FamilySpec] = Field(min_length=1)
    order_salt: str = ""
    held_out: str | None = None
    """A set of the same archive whose selected videos this one leaves out."""


class IdphSettings(ManifestSettings, IdphRule):
    repo_url: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    archive: str = Field(min_length=1)
    archive_sha256: str = Field(pattern=SHA256_PATTERN)
    archive_dir: str | None = None
    """The dataset raw directory the archive is extracted under; None: the set's own."""
    source: str = Field(min_length=1)
    selection: str = Field(min_length=1)

    def rule(self) -> IdphRule:
        return IdphRule.model_validate(self.model_dump(include=set(IdphRule.model_fields)))


class IdphRow(ManifestRow):
    source: str = Field(min_length=1)
    """The original video, relative to the directory the archive is extracted under."""
    source_sha256: str = Field(pattern=SHA256_PATTERN)

    def unique(self) -> dict[str, str]:
        return {"source": self.source}


class IdphCandidate(FrozenModel):
    family: str
    file: str
    order_key: str
    width: int
    height: int
    frames: int
    fps: float
    sha256: str
    status: str


class FamilyCounts(FrozenModel):
    """One family's files by what the rule did with them; ``eligible`` passed every leave-out
    rule (taken, failed or unused)."""

    files: int
    seen: int
    copies: int
    held_out: int
    undecodable: int
    too_low: int
    too_short: int
    eligible: int
    failed: int
    taken: int


class IdphSelection(FrozenModel):
    """What a selection examined and why, with the counts per family; written once, beside the
    manifest."""

    revision: str
    rule: IdphRule
    counts: dict[str, FamilyCounts]
    candidates: tuple[IdphCandidate, ...]


def family_counts(candidates: Sequence[IdphCandidate]) -> dict[str, FamilyCounts]:
    statuses: dict[str, list[str]] = {}
    for c in candidates:
        statuses.setdefault(c.family, []).append(c.status)
    return {
        family: FamilyCounts(
            files=len(found),
            seen=found.count(SEEN),
            copies=found.count(COPY),
            held_out=found.count(HELD_OUT),
            undecodable=found.count(UNDECODABLE),
            too_low=found.count(TOO_LOW),
            too_short=found.count(TOO_SHORT),
            eligible=sum(status in (TAKEN, FAILED, UNUSED) for status in found),
            failed=found.count(FAILED),
            taken=found.count(TAKEN),
        )
        for family, found in statuses.items()
    }


@dataclass(frozen=True)
class Probe:
    width: int
    height: int
    frames: int
    fps: float
    decodable: bool

    @property
    def seconds(self) -> float:
        return self.frames / self.fps if self.fps > 0 else 0.0


def probe(path: Path) -> Probe:
    """Container metadata and whether a first frame decodes."""
    capture = cv2.VideoCapture(str(path))
    try:
        ok, _ = capture.read()
        return Probe(
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            decodable=bool(ok),
        )
    finally:
        capture.release()


def order_key(family: str, file_name: str, salt: str = "") -> str:
    return text_sha256(f"{salt}{family}/{file_name}")


@dataclass(frozen=True)
class Exclusions:
    copy: bool
    held_out: bool


def left_out(stem: str, excluded: Exclusions, found: Probe, rule: IdphRule) -> str | None:
    """Why a candidate is left out before it is tried, or None when it is eligible."""
    if stem in rule.seen:
        return SEEN
    if excluded.copy:
        return COPY
    if excluded.held_out:
        return HELD_OUT
    if not found.decodable:
        return UNDECODABLE
    if found.height < rule.min_height:
        return TOO_LOW
    if found.seconds < rule.min_seconds:
        return TOO_SHORT
    return None


def frame_times_ms(path: Path) -> list[float]:
    """The presentation time of every frame, in milliseconds, in decoding order."""
    capture = cv2.VideoCapture(str(path))
    try:
        times = []
        while capture.grab():
            times.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)))
        return times
    finally:
        capture.release()


def resampled(times_ms: Sequence[float], fps: float, max_seconds: float) -> NDArray[np.int64]:
    """The source frame of every output frame ``k``: the one nearest in time to ``k / fps``
    seconds after the first frame (the earlier on a tie), for ``k / fps`` up to the last source
    frame and below ``max_seconds``. ``ValueError`` when the times do not increase."""
    times = (np.asarray(times_ms, dtype=np.float64) - times_ms[0]) / 1000.0
    if len(times) == 0 or bool(np.any(np.diff(times) <= 0)):
        raise ValueError("the frame timestamps do not increase")
    count = min(math.floor(times[-1] * fps + 1e-9) + 1, math.ceil(max_seconds * fps - 1e-9))
    targets = np.arange(count, dtype=np.float64) / fps
    after = np.clip(np.searchsorted(times, targets, side="left"), 0, len(times) - 1)
    before = np.clip(after - 1, 0, len(times) - 1)
    earlier = (targets - times[before]) <= (times[after] - targets) + TIE_S
    return np.where(earlier, before, after).astype(np.int64)


def picked_frames(path: Path, picks: Sequence[int]) -> Iterator[Frames]:
    """The RGB frames ``picks`` (non-decreasing source indices), one per output frame."""
    wanted = Counter(picks)
    capture = cv2.VideoCapture(str(path))
    try:
        for index in range(max(picks) + 1):
            if not capture.grab():
                raise MissingInputError(f"{path}: cannot decode frame {index}")
            if index in wanted:
                ok, bgr = capture.retrieve()
                if not ok:
                    raise MissingInputError(f"{path}: cannot decode frame {index}")
                rgb = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
                for _ in range(wanted[index]):
                    yield rgb
    finally:
        capture.release()


def transcode(source: Path, target: Path, picks: Sequence[int], fps: float) -> None:
    """The frames ``picks`` of ``source`` at ``fps``, lossless, at their native size."""
    frames = picked_frames(source, picks)
    first = next(frames)
    size = (int(first.shape[1]), int(first.shape[0]))
    with video_writer(target, fps, size, LOSSLESS_FOURCC, LOSSLESS_SUFFIX) as write:
        write(first)
        for frame in frames:
            write(frame)


@dataclass(frozen=True)
class Selected:
    rows: tuple[IdphRow, ...]
    candidates: tuple[IdphCandidate, ...]


Log = Callable[[str], None]


@dataclass(frozen=True)
class Catalog:
    """Every family's files in its order, each file's sha256, and the copies: the files whose
    content was met before, in a family earlier by name or earlier in the same family."""

    files: Mapping[str, tuple[Path, ...]]
    sha256: Mapping[Path, str]
    copies: frozenset[Path]


def catalog(s: IdphSettings, root: Path) -> Catalog:
    files: dict[str, tuple[Path, ...]] = {}
    digests: dict[Path, str] = {}
    met: set[str] = set()
    copies: set[Path] = set()
    for family in sorted(s.families):
        videos = root / s.source / family / VIDEO_DIR
        if not videos.is_dir():
            raise MissingInputError(f"{videos} is missing: extract the archive under {root}")
        files[family] = tuple(
            sorted(videos.glob(VIDEO_GLOB), key=lambda p: order_key(family, p.name, s.order_salt))
        )
        for path in files[family]:
            digests[path] = file_sha256(path)
            if digests[path] in met:
                copies.add(path)
            met.add(digests[path])
    return Catalog(files, digests, frozenset(copies))


def select_family(
    s: IdphSettings,
    root: Path,
    out: Path,
    family: str,
    found_in: Catalog,
    held: frozenset[str],
    log: Log,
) -> Selected:
    """The family's rows and every candidate it examined, its clips written under ``out``;
    ``held`` are the sha256 of the held-out set's videos."""
    spec = s.families[family]
    rows: list[IdphRow] = []
    examined: list[IdphCandidate] = []
    for path in found_in.files[family]:
        found = probe(path)
        excluded = Exclusions(path in found_in.copies, found_in.sha256[path] in held)
        status = left_out(path.stem, excluded, found, s)
        if status is None and len(rows) == spec.clips:
            status = UNUSED
        if status is None:
            row = _taken(s, root, out, family, path, found, found_in.sha256[path])
            status = FAILED if row is None else TAKEN
            rows += [] if row is None else [row]
        examined.append(_candidate(s, family, path, found, found_in.sha256[path], status))
    if len(rows) < spec.clips:
        log(f"{family}: {len(rows)} of {spec.clips} clips")
    return Selected(tuple(rows), tuple(examined))


def _taken(
    s: IdphSettings,
    root: Path,
    out: Path,
    family: str,
    path: Path,
    found: Probe,
    source_sha256: str,
) -> IdphRow | None:
    times = frame_times_ms(path)
    if len(times) < found.frames:
        return None
    try:
        picks = resampled(times, s.fps, s.max_seconds)
    except ValueError:
        return None
    clip_id = f"{family}{ID_SEPARATOR}{path.stem}"
    target = out / CLIPS_DIR / f"{clip_id}{LOSSLESS_SUFFIX}"
    transcode(path, target, [int(i) for i in picks], s.fps)
    kept = len(picks) / s.fps
    return IdphRow(
        clip_id=clip_id,
        file=str(target.relative_to(out)),
        sha256=file_sha256(target),
        scenario=family,
        queries=s.families[family].queries,
        notes=(
            f"source {found.frames} frames {found.seconds:.3f} s at {found.fps:.3f} fps; "
            f"kept {len(picks)} frames {kept:.3f} s; "
            f"{len(picks) - len(set(picks.tolist()))} repeated"
        ),
        source=str(path.relative_to(root)),
        source_sha256=source_sha256,
    )


def _candidate(
    s: IdphSettings, family: str, path: Path, found: Probe, sha256: str, status: str
) -> IdphCandidate:
    return IdphCandidate(
        family=family,
        file=path.name,
        order_key=order_key(family, path.name, s.order_salt),
        width=found.width,
        height=found.height,
        frames=found.frames,
        fps=found.fps,
        sha256=sha256,
        status=status,
    )
