"""The extensions a calibration reads from the session: the base dataset's ``checks_only`` subsets
and the extension stores (``calibration.extension_stores``), other rendered versions of the
calibration dataset.

A store's checks run on its own manifests, with its own cache identity. Its reports and sigma
pairs are then relabelled ``<version>/<id>``, so its clip and scene ids never collide with the
base's and a relabelled manifest never reaches a dataset source.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Final

from physverify.calibration.artifact import clip_ids_hash
from physverify.calibration.collect import sigma_pairs
from physverify.calibration.development import is_development
from physverify.calibration.extension import (
    Extension,
    StorePart,
    StoreRun,
    declared,
    extension_of,
    joined,
    unloaded,
)
from physverify.calibration.fit import FitMeta
from physverify.calibration.session import Reports, Session, fit_meta, live_reports
from physverify.calibration.settings import CalibrationSettings, ExtensionStore
from physverify.calibration.sigma_recalibration import SigmaPair
from physverify.core.errors import ConfigError, MissingInputError, UsageError
from physverify.datasets._base import DatasetSource, ScopedSubset, dataset_identity
from physverify.datasets._versions import VersionedStoreSource
from physverify.schema.checks import InputLevel
from physverify.schema.clip import ClipManifest, Split
from physverify.synth.scene_scope import scene_of
from physverify.verification.runner import VerificationReport

STORE_SEPARATOR: Final = "/"
DISABLE: Final = "--set calibration.extension_stores=[]"
BASE_STORE: Final = "-"
"""The version a launcher lists for an extension of the base dataset (``run_query.py
calib-extensions``)."""


def stored_id(version: str, name: str) -> str:
    """A clip, scene or subset id of store ``version`` in the calibration's namespace."""
    return f"{version}{STORE_SEPARATOR}{name}"


def relabelled_clip(version: str, clip: ClipManifest) -> ClipManifest:
    scene = clip.scene_id
    return replace(
        clip,
        clip_id=stored_id(version, clip.clip_id),
        scene_id=None if scene is None else stored_id(version, scene),
    )


def relabelled(version: str, report: VerificationReport) -> VerificationReport:
    return VerificationReport(
        results=tuple(replace(r, clip_id=stored_id(version, r.clip_id)) for r in report.results),
        table=tuple(replace(r, clip_id=stored_id(version, r.clip_id)) for r in report.table),
        clips=tuple(relabelled_clip(version, c) for c in report.clips),
    )


def applicable(source: DatasetSource, settings: CalibrationSettings) -> tuple[ExtensionStore, ...]:
    """The stores a calibration on ``source`` reads. These are the stores of the calibration
    dataset and never those of a development set."""
    if source.name != settings.dataset or is_development(source, settings):
        return ()
    return settings.extension_stores


def require_no_stores(session: Session, source: DatasetSource) -> None:
    """``calibrate fit --from-run`` reads verify runs of the base dataset only."""
    stores = applicable(source, session.config.calibration)
    if stores:
        raise UsageError(
            f"calibrate fit --from-run does not read extension stores "
            f"({', '.join(s.version for s in stores)}): fit live, or drop them with {DISABLE}"
        )


def calib_extension(
    session: Session, source: DatasetSource, base: Sequence[ClipManifest], wanted: Sequence[str]
) -> Extension:
    """The extensions of the ``base`` calib, announced; none with ``--clips``."""
    if wanted:
        return Extension()
    found = whole_extension(session, source, base)
    _announce(session, found)
    return found


def whole_extension(
    session: Session, source: DatasetSource, base: Sequence[ClipManifest]
) -> Extension:
    """What a fit without ``--clips`` reads besides ``base``: the dataset's ``checks_only`` subsets
    that no exclusive store supersedes, and the extension stores that apply."""
    stores = applicable(source, session.config.calibration)
    subsets = declared(source)
    if not subsets and not stores:
        return Extension()
    checks = [u.check_id for u in session.check_units()]
    read, superseded = _superseded(subsets, stores)
    parts = tuple(_read_store(source, store, checks) for store in stores)
    _require_own_identity(source, parts)
    return replace(extension_of(read, base, checks), stores=parts, superseded=superseded)


def population(
    session: Session, source: DatasetSource, base: Sequence[ClipManifest]
) -> tuple[ClipManifest, ...]:
    """The clips of a fit without ``--clips``: the whole calib ``base`` and every extension."""
    whole = whole_extension(session, source, base)
    return (*base, *whole.clips, *whole.stored_clips)


def store_run(
    session: Session, extension: Extension, levels: Sequence[InputLevel], no_sigma: bool
) -> StoreRun:
    """Each store's checks and sigma pairs on its own manifests, then relabelled."""
    by_level: dict[InputLevel, VerificationReport] = {}
    pairs: list[SigmaPair] = []
    for part in extension.stores:
        reports = live_reports(session, part.source, part.raw, levels)
        _require_loaded(reports, part)
        version = part.store.version
        if InputLevel.PERCEIVED in levels and not no_sigma:
            found = _sigma_pairs(session, part, reports)
            pairs += [replace(p, scene_id=stored_id(version, p.scene_id)) for p in found]
        for level, report in reports.by_level.items():
            own = relabelled(version, report)
            by_level[level] = joined(by_level[level], own) if level in by_level else own
    return StoreRun(by_level, tuple(pairs))


def calib_meta(
    session: Session,
    source: DatasetSource,
    subset: str,
    extension: Extension,
    reports: Reports,
    stored: StoreRun,
) -> FitMeta:
    """``fit_meta`` counting the base and store clips; the dataset version is read from the base
    clips alone."""
    clips = (*reports.clips, *stored.clips)
    meta = fit_meta(session, source, extension.label(subset, clips), reports.clips)
    if not stored.clips:
        return meta
    counted = {
        "n_clips": len(clips),
        "n_scenes": len({scene_of(c) for c in clips}),
        "clip_ids_hash": clip_ids_hash(clips),
    }
    return replace(meta, dataset=meta.dataset.model_copy(update=counted))


def superseded_names(
    scoped: Mapping[str, Sequence[str]], stores: Sequence[ExtensionStore]
) -> frozenset[str]:
    """The ``checks_only`` subsets (name -> checks) whose checks are all exclusive to ``stores``,
    which fit them instead. A subset with only some exclusive checks is refused."""
    exclusive = {c for s in stores if s.exclusive for c in s.checks_only}
    found: set[str] = set()
    for name, checks in scoped.items():
        covered = sorted(exclusive.intersection(checks))
        if covered and len(covered) < len(set(checks)):
            raise ConfigError(
                f"subset {name!r} counts for {list(checks)}, of which only {covered} are "
                f"exclusive to calibration.extension_stores: set "
                f"dataset.subsets.{name}.checks_only, or drop the stores with {DISABLE}"
            )
        if covered:
            found.add(name)
    return frozenset(found)


def _superseded(
    subsets: Sequence[ScopedSubset], stores: Sequence[ExtensionStore]
) -> tuple[tuple[ScopedSubset, ...], tuple[ScopedSubset, ...]]:
    """(read, superseded)."""
    names = superseded_names({s.name: s.checks for s in subsets}, stores)
    return (
        tuple(s for s in subsets if s.name not in names),
        tuple(s for s in subsets if s.name in names),
    )


def _read_store(
    source: DatasetSource, store: ExtensionStore, check_ids: Sequence[str]
) -> StorePart:
    unknown = sorted(set(store.checks_only) - set(check_ids))
    if unknown:
        raise ConfigError(
            f"extension store {store.version}: checks_only names inactive checks {unknown} "
            f"(drop the stores with {DISABLE})"
        )
    if not isinstance(source, VersionedStoreSource):
        raise ConfigError(
            f"{source.name} cannot read another dataset version: drop "
            f"calibration.extension_stores with {DISABLE}"
        )
    other = source.at_version(store.version)
    try:
        found = other.clips(store.subset)
    except (UsageError, MissingInputError) as exc:
        raise UsageError(f"extension store {store.version}: {exc} (or drop it: {DISABLE})") from exc
    raw = tuple(c for c in found if c.split is Split.CALIB)
    if not raw:
        raise UsageError(
            f"extension store {store.version}: subset {store.subset!r} has no split=calib clip "
            f"({len(found)} clips): name a calib subset, or drop the store with {DISABLE}"
        )
    relabelled_clips = tuple(relabelled_clip(store.version, c) for c in raw)
    return StorePart(stored_id(store.version, store.subset), store, other, raw, relabelled_clips)


def _require_own_identity(source: DatasetSource, parts: Sequence[StorePart]) -> None:
    """A store sharing its cache identity with the base or another store would read their keys."""
    seen = {dataset_identity(source): f"the base {source.name}"}
    for part in parts:
        identity = dataset_identity(part.source)
        if identity is None:
            raise ConfigError(
                f"extension store {part.store.version} has no cache identity (drop it: {DISABLE})"
            )
        if identity in seen:
            raise ConfigError(
                f"extension store {part.store.version} has the cache identity of {seen[identity]} "
                f"({identity}): a store is another rendered content (drop it: {DISABLE})"
            )
        seen[identity] = f"extension store {part.store.version}"


def _require_loaded(reports: Reports, part: StorePart) -> None:
    """A store clip without inputs would silently leave its checks without it."""
    store = part.store
    for level, report in sorted(reports.by_level.items()):
        lost = unloaded(report, {c.clip_id for c in part.raw})
        if lost:
            clip, error = next(iter(lost.items()))
            raise UsageError(
                f"extension {part.name}: {len(lost)} of {len(part.raw)} clips have no "
                f"{level.value} input ({clip}: {error}); run `physverify --set "
                f"dataset.version={store.version} extract run --dataset {part.source.name} "
                f"--subset {store.subset}`, or disable the extension stores with {DISABLE}"
            )


def _sigma_pairs(session: Session, part: StorePart, reports: Reports) -> tuple[SigmaPair, ...]:
    measured = sigma_pairs(
        reports.by_level[InputLevel.ORACLE],
        reports.by_level[InputLevel.PERCEIVED],
        session.subject_lookup(part.source),
        session.config.min_span_iou,
    )
    session.echo(
        f"sigma pairs: {len(measured.pairs)} in {part.name} "
        f"({len(measured.unpaired_clips)} clips without a subject map)"
    )
    return measured.pairs


def _announce(session: Session, extension: Extension) -> None:
    for subset in extension.superseded:
        by = sorted(
            p.store.version
            for p in extension.stores
            if p.store.exclusive and set(p.store.checks_only) & set(subset.checks)
        )
        session.echo(
            f"extension {subset.name}: superseded by {', '.join(by)} ({', '.join(subset.checks)})"
        )
    scoped = [(s.name, s.checks, s.clips, "") for s in extension.subsets]
    scoped += [
        (p.name, p.store.checks_only, p.clips, " (exclusive)" if p.store.exclusive else "")
        for p in extension.stores
    ]
    for name, checks, clips, mark in scoped:
        scenes = len({scene_of(c) for c in clips})
        session.echo(
            f"extension {name}: {len(clips)} clips, {scenes} scenes, "
            f"only for {', '.join(checks)}{mark}"
        )
