"""Services wired from an application context: what several commands build the same way."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path
from typing import Protocol, TypeGuard

from physverify.baselines.verifier_values import B1
from physverify.calibration.api import calibration_api
from physverify.checks._base import CHECKS
from physverify.config.plugin_context import PluginContext, registry_of
from physverify.core.errors import ConfigError
from physverify.core.registry import satisfies
from physverify.datasets._base import DATASETS, DatasetSource, HumanLabelSource, dataset_from
from physverify.diagnosis.chain_runner import ChainRunner
from physverify.diagnosis.verification_adapter import VerificationCheckSuite
from physverify.extraction._base import PROVIDERS, StageObserver
from physverify.extraction.pipeline import PipelineDeps
from physverify.extraction.pipeline_resources import ProcRssProbe
from physverify.extraction.plan import ResolvedPlan, resolve_plan
from physverify.extraction.routes import PlanResolver
from physverify.finetune.candidate_scoring import build_scorer
from physverify.finetune.scorers._base import SCORERS, AggregateScorer
from physverify.finetune.scorers.graded import VoteAt, graded_score_settings
from physverify.generator_comparison.judges._base import JUDGES, ExternalJudge, Judge
from physverify.generator_comparison.settings import ComparisonSettings
from physverify.schema.checks import InputLevel
from physverify.schema.stages import Stage
from physverify.verification._base import POLICIES
from physverify.verification.check_routes import input_plans_by_route, perceived_routed_source
from physverify.verification.check_set import active_checks_hash, occlusion_thresholds
from physverify.verification.inputs import InputSource, refuse_heavy
from physverify.verification.scope import check_scope


class LockingContext(PluginContext, Protocol):
    """A plugin context that also hands out the machine's heavy lock."""

    def heavy_lock(self) -> AbstractContextManager[object]: ...


def dataset_for(context: PluginContext, name: str) -> DatasetSource:
    """Dataset ``name`` of the context's registry, built from its settings."""
    return dataset_from(registry_of(context, DATASETS), name, context.settings)


def pipeline_deps(
    context: LockingContext,
    observer: StageObserver | None,
    heavy_lock: Callable[[], AbstractContextManager[object]] | None = None,
) -> PipelineDeps:
    """``heavy_lock`` replaces the machine lock, for example with one that refuses in commands that
    must never run a heavy stage."""
    settings = context.settings
    return PipelineDeps.build(
        settings.paths,
        settings.paths.cache_dir,
        heavy_lock or context.heavy_lock,
        device=settings.runtime.device,
        threads=settings.runtime.threads,
        observer=observer,
        rss=ProcRssProbe(),
        registry=context.registry,
    )


def plan_for(
    context: PluginContext,
    *,
    dataset: str,
    gt_stages: tuple[Stage, ...] = (),
    fps: float | None = None,
    max_side: int | None = None,
) -> ResolvedPlan:
    """The extraction plan of the context's providers, checked against its checks' occlusion."""
    return _resolver(context, dataset, gt_stages, fps, max_side)(context.settings)


def input_plans_for(
    context: PluginContext,
    *,
    dataset: str,
    gt_stages: tuple[Stage, ...] = (),
    fps: float | None = None,
    max_side: int | None = None,
) -> tuple[ResolvedPlan, dict[str, ResolvedPlan]]:
    """The plan of :func:`plan_for` and every input route's plan that differs from it."""
    resolve = _resolver(context, dataset, gt_stages, fps, max_side)
    return input_plans_by_route(context.settings, resolve, registry_of(context, CHECKS))


def perceived_source(
    context: LockingContext,
    dataset: DatasetSource,
    level: InputLevel,
    gt_stages: tuple[Stage, ...] = (),
    heavy_lock: Callable[[], AbstractContextManager[object]] | None = None,
) -> InputSource:
    """Cached perceived inputs of ``dataset``, each routed check reading its route's plan. A stage
    that would need the heavy lock is refused unless ``heavy_lock`` replaces that refusal."""
    lock = heavy_lock or partial(refuse_heavy, dataset.name)
    return perceived_routed_source(
        context.settings,
        dataset,
        _resolver(context, dataset.name, gt_stages, None, None),
        registry_of(context, CHECKS),
        pipeline_deps(context, None, lock),
        level,
    )


def _resolver(
    context: PluginContext,
    dataset: str,
    gt_stages: tuple[Stage, ...],
    fps: float | None,
    max_side: int | None,
) -> PlanResolver:
    providers = registry_of(context, PROVIDERS)
    occlusion = occlusion_thresholds(context.settings, registry_of(context, CHECKS))
    return partial(
        resolve_plan,
        providers=providers,
        dataset=dataset,
        occlusion=occlusion,
        gt_stages=gt_stages,
        fps=fps,
        max_side=max_side,
    )


def chain_runner(context: PluginContext, deps: PipelineDeps, dataset: DatasetSource) -> ChainRunner:
    """Chain variants of ``dataset`` over the context's providers and checks."""
    return ChainRunner(
        context.settings,
        registry_of(context, PROVIDERS),
        registry_of(context, CHECKS),
        deps,
        dataset,
    )


def checks_hash_for(context: PluginContext) -> str:
    """The ``checks_hash`` of the context's check registry under its ``[checks]`` overrides."""
    return active_checks_hash(context.settings, registry_of(context, CHECKS))


def excluded_checks(context: PluginContext, *, preregistered: bool = False) -> frozenset[str]:
    """The checks ``[check_scope]`` leaves out, with its decision record merged (read at the
    rules' preregistered bounds with ``preregistered``). The time-dependent ones are kept."""
    scope = check_scope(context.settings, registry_of(context, CHECKS))
    return (scope.preregistered() if preregistered else scope).excluded(time_dependent=False)


def check_suite(context: PluginContext) -> VerificationCheckSuite:
    """The diagnosis adapter over the context's checks, policy and thresholds."""
    return VerificationCheckSuite.build(
        context.settings, registry_of(context, CHECKS), registry_of(context, POLICIES)
    )


def scorer_for(context: PluginContext, name: str) -> AggregateScorer:
    """Scorer ``name`` of the context's registry, over its checks, inside ``[check_scope]``."""
    return build_scorer(
        name,
        context.settings,
        scorers=registry_of(context, SCORERS),
        checks=registry_of(context, CHECKS),
    )


def verifier_b1(context: PluginContext) -> B1:
    """B1 without the checks ``[check_scope]`` leaves out (``excluded_checks``), with the
    ``[graded_score]`` vote."""
    vote = graded_score_settings(context.settings).vote
    return B1(calibration_api(), excluded_checks(context), vote)


def control_b1(context: PluginContext, vote: VoteAt) -> B1:
    """B1 of the first run's configuration: ``vote``, and the checks ``[check_scope]`` leaves out
    with its decision record read at the rules' preregistered bounds."""
    return B1(calibration_api(), excluded_checks(context, preregistered=True), vote)


def external_judge(context: PluginContext, cfg: ComparisonSettings, workdir: Path) -> Judge:
    """The judge named by ``[h3] external_judge``, built from its own configuration."""
    registry = registry_of(context, JUDGES)
    judge = registry.get(cfg.external_judge)
    if judge is None:
        raise ConfigError(
            f"[h3] external_judge {cfg.external_judge!r} is unknown; known: {sorted(registry)}"
        )
    if not _is_external(judge):
        raise ConfigError(f"[h3] external_judge {cfg.external_judge!r} cannot be built from config")
    return judge.from_config(cfg, workdir)


def label_source_class(context: PluginContext, key: str, name: str) -> type[HumanLabelSource]:
    """Dataset ``name`` (configured as ``key``) of the context's registry, which must publish
    human labels."""
    registry = registry_of(context, DATASETS)
    source = registry.get(name)
    if source is None:
        raise ConfigError(f"{key} {name!r} is unknown; known: {sorted(registry)}")
    if not _publishes_labels(source):
        raise ConfigError(f"{key} {name!r} publishes no human labels")
    return source


def _is_external(judge: type[Judge]) -> TypeGuard[type[ExternalJudge]]:
    return satisfies(judge, ExternalJudge)


def _publishes_labels(source: type[DatasetSource]) -> TypeGuard[type[HumanLabelSource]]:
    return satisfies(source, HumanLabelSource)
