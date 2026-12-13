"""Calibration extensions (``checks_only`` subsets and extension stores): whole calib scenes added
for some checks.

An extension scene keeps only the rows, results and sigma pairs of its checks, and its clips never
enter the aggregate score. ``dev_score`` folds the base scenes exactly as without it. So every
other check, the aggregate's population and the base partition are those of the base calib.
An exclusive store's checks are fitted on extension scenes alone (``LevelData.exclusive_checks``).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

from physverify.calibration.artifact import clip_ids_hash
from physverify.calibration.fit import FitMeta, LevelData
from physverify.calibration.settings import ExtensionStore
from physverify.calibration.sigma_recalibration import SigmaPair
from physverify.core.errors import ConfigError
from physverify.datasets._base import DatasetSource, ScopedSubset, ScopedSubsetSource
from physverify.schema.checks import AbstainReason, CheckResult, InputLevel
from physverify.schema.clip import ClipManifest, Split
from physverify.synth.scene_scope import scene_of
from physverify.verification.runner import VerificationReport


@dataclass(frozen=True)
class ExtensionScope:
    """scene -> the checks it counts for; a scene not listed counts for every check.
    ``exclusive``: checks fitted on the listed scenes alone."""

    checks_by_scene: Mapping[str, frozenset[str]] = field(default_factory=dict)
    exclusive: frozenset[str] = frozenset()

    @property
    def scenes(self) -> frozenset[str]:
        return frozenset(self.checks_by_scene)

    def allows(self, scene_id: str, check_id: str) -> bool:
        checks = self.checks_by_scene.get(scene_id)
        return checks is None or check_id in checks


NO_EXTENSION = ExtensionScope()


@dataclass(frozen=True)
class StorePart:
    """An extension store as one calibration reads it: ``raw`` are the store's own calib clips,
    which its checks run on; ``clips`` are the same clips relabelled into the calibration's
    namespace, which they are fitted under."""

    name: str
    store: ExtensionStore
    source: DatasetSource
    raw: tuple[ClipManifest, ...]
    clips: tuple[ClipManifest, ...]


@dataclass(frozen=True)
class Extension:
    """The calib clips the extensions add to a base calib, and the scope they count in:
    ``subsets`` of the base dataset (``clips``, run on its source) and extension ``stores``;
    ``superseded`` subsets are not read because an exclusive store fits their checks."""

    subsets: tuple[ScopedSubset, ...] = ()
    stores: tuple[StorePart, ...] = ()
    superseded: tuple[ScopedSubset, ...] = ()

    @property
    def clips(self) -> tuple[ClipManifest, ...]:
        return tuple(c for subset in self.subsets for c in subset.clips)

    @property
    def stored_clips(self) -> tuple[ClipManifest, ...]:
        return tuple(c for part in self.stores for c in part.clips)

    @property
    def scope(self) -> ExtensionScope:
        found: dict[str, frozenset[str]] = {}
        parts = [(s.checks, s.clips) for s in self.subsets]
        parts += [(p.store.checks_only, p.clips) for p in self.stores]
        for checks, clips in parts:
            for clip in clips:
                scene = scene_of(clip)
                found[scene] = found.get(scene, frozenset()) | frozenset(checks)
        exclusive = frozenset(
            c for p in self.stores if p.store.exclusive for c in p.store.checks_only
        )
        return ExtensionScope(found, exclusive)

    def label(self, base: str, clips: Sequence[ClipManifest]) -> str:
        """``base`` joined with every extension that has a clip among ``clips``."""
        ids = {c.clip_id for c in clips}
        named = [(s.name, s.clips) for s in self.subsets] + [(p.name, p.clips) for p in self.stores]
        used = [name for name, own in named if any(c.clip_id in ids for c in own)]
        return "+".join([base, *used])


@dataclass(frozen=True)
class StoreRun:
    """What the extension stores add to a calib run, relabelled: their reports per level and their
    sigma pairs, measured on the stores' own manifests."""

    by_level: Mapping[InputLevel, VerificationReport] = field(default_factory=dict)
    pairs: tuple[SigmaPair, ...] = ()

    @property
    def clips(self) -> tuple[ClipManifest, ...]:
        return next(iter(self.by_level.values())).clips if self.by_level else ()

    def joined(self, level: InputLevel, report: VerificationReport) -> VerificationReport:
        added = self.by_level.get(level)
        return report if added is None else joined(report, added)


NO_STORES = StoreRun()


def joined(a: VerificationReport, b: VerificationReport) -> VerificationReport:
    return VerificationReport(
        results=(*a.results, *b.results), table=(*a.table, *b.table), clips=(*a.clips, *b.clips)
    )


def declared(source: DatasetSource) -> tuple[ScopedSubset, ...]:
    """The dataset's check-scoped subsets that have a calib clip."""
    if not isinstance(source, ScopedSubsetSource):
        return ()
    return tuple(
        replace(s, clips=calib)
        for s in source.scoped_subsets()
        if (calib := tuple(c for c in s.clips if c.split is Split.CALIB))
    )


def extension_of(
    subsets: Sequence[ScopedSubset], base: Sequence[ClipManifest], check_ids: Collection[str]
) -> Extension:
    """The clips of ``subsets`` in scenes ``base`` lacks (a base scene stays the base's alone),
    scoped to active checks."""
    base_scenes = {scene_of(c) for c in base}
    seen: set[str] = set()
    found: list[ScopedSubset] = []
    for subset in subsets:
        unknown = sorted(set(subset.checks) - set(check_ids))
        if unknown:
            raise ConfigError(
                f"subset {subset.name!r}: checks_only names inactive checks {unknown} "
                f"(disable it with --set dataset.subsets.{subset.name}.checks_only=[])"
            )
        added = tuple(
            c for c in subset.clips if scene_of(c) not in base_scenes and c.clip_id not in seen
        )
        seen |= {c.clip_id for c in added}
        found.append(replace(subset, clips=added))
    return Extension(tuple(s for s in found if s.clips))


def with_population(meta: FitMeta, clips: Sequence[ClipManifest]) -> FitMeta:
    """``meta`` with the population of a fit without ``--clips``: the whole calib base and every
    extension of it (``clips``), so the artifact tells a whole fit from one on chosen clips."""
    dataset = meta.dataset.model_copy(update={"population_hash": clip_ids_hash(clips)})
    return replace(meta, dataset=dataset)


def unloaded(report: VerificationReport, clip_ids: Collection[str]) -> dict[str, str]:
    """clip -> error, for the ``clip_ids`` whose every result abstains ``MISSING_INPUT``: no input
    reached any of their checks (e.g. a heavy stage not in the cache)."""
    by_clip: dict[str, list[CheckResult]] = {}
    for result in report.results:
        if result.clip_id in clip_ids:
            by_clip.setdefault(result.clip_id, []).append(result)
    return {
        clip: next((str(e) for r in results if (e := r.details.get("error"))), "missing input")
        for clip, results in sorted(by_clip.items())
        if all(r.abstain_reason is AbstainReason.MISSING_INPUT for r in results)
    }


def restrict(data: LevelData, scope: ExtensionScope, scene_by_clip: Mapping[str, str]) -> LevelData:
    """``data`` without what an extension scene contributes to checks outside its scope."""
    if not scope.checks_by_scene and not scope.exclusive:
        return data
    pairs = data.sigma_pairs
    return replace(
        data,
        rows=tuple(r for r in data.rows if scope.allows(r.scene_id, r.check_id)),
        results=tuple(
            r
            for r in data.results
            if r.clip_id not in scene_by_clip or scope.allows(scene_by_clip[r.clip_id], r.check_id)
        ),
        sigma_pairs=None
        if pairs is None
        else tuple(p for p in pairs if scope.allows(p.scene_id, p.check_id)),
        extension_scenes=data.extension_scenes | scope.scenes,
        exclusive_checks=data.exclusive_checks | scope.exclusive,
    )
