"""Input routes per check: a routed check reads its route's inputs, every other check the main
plan's, and a size-change check never reads a depth taken from the apparent size."""

from __future__ import annotations

import importlib
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path

import check_scenarios as sc
import pytest
from settings_factory import SettingsFactory
from wiring import resolve_plan

from physverify.app import plugins
from physverify.app.plugins import PLUGIN_KINDS
from physverify.checks._base import Check, CheckInputs, unscored
from physverify.checks._params import CommonParams
from physverify.config.models import Settings
from physverify.core.errors import ConfigError
from physverify.core.registry import discover
from physverify.extraction._base import (
    StageProvider,
    derives_depth_from_size,
    provider_key,
    validate_provider,
)
from physverify.extraction.plan import ResolvedPlan
from physverify.schema.checks import AbstainReason, CheckResult, InputLevel
from physverify.schema.clip import ClipManifest
from physverify.schema.stages import Stage
from physverify.verification.check_routes import (
    FORBIDS_SIZE_DERIVED_DEPTH_ATTR,
    RoutedSource,
    check_routing,
    forbids_size_derived_depth,
    input_plans,
    input_plans_by_route,
    routed_inputs,
    size_change_checks,
)
from physverify.verification.check_set import (
    CHECKS_SECTION,
    ChecksSettings,
    active_checks_hash,
    build_checks,
    checks_hash,
)
from physverify.verification.inputs import ClipInputs, InputSource, PerceivedSource, provenance
from physverify.verification.policies.raw import RawPolicy
from physverify.verification.runner import VerificationRunner, configured_suite
from physverify.verification.thresholding import ThresholdTable

AREA_LIFT = "backproject_area_depth"
CONTOUR_LIFT = "backproject_contour_circle"
ROUTE_AREA = (f"verification.routes.area_depth.lift={AREA_LIFT}",)
ROUTED_R3A = (*ROUTE_AREA, "verification.check_routes.R3a=area_depth")
DATASET = "synthetic_fixture"
Providers = Mapping[str, type[StageProvider]]
Checks = Mapping[str, type[Check]]


class PlanSource:
    """Inputs whose provenance names the stage providers ``names``."""

    def __init__(self, names: Mapping[Stage, str]) -> None:
        self.names = dict(names)

    @classmethod
    def of(cls, plan: ResolvedPlan) -> PlanSource:
        return cls(plan.names)

    def load(self, clips: Sequence[ClipManifest]) -> Iterator[ClipInputs]:
        for clip in clips:
            case = sc.parabola(clip_id=clip.clip_id)
            inputs = case.inputs(provenance=provenance(self.names, None))
            yield ClipInputs(case.clip, inputs, None)


def source_for(
    settings: Settings, providers: Providers | None = None, checks: Checks | None = None
) -> InputSource:
    registry = PLUGIN_KINDS["providers"]() if providers is None else providers
    resolve = partial(resolve_plan, providers=registry, dataset=DATASET)
    found = PLUGIN_KINDS["checks"]() if checks is None else checks
    return routed_inputs(settings, resolve, found, PlanSource.of)


def lift_by_check(settings: Settings, providers: Providers | None = None) -> dict[str, str]:
    (item,) = source_for(settings, providers).load([sc.parabola(clip_id="c").clip])
    found: dict[str, str] = {}
    for check in plugins.configured("checks", settings).values():
        inputs = item.for_check(check.check_id).inputs
        assert inputs is not None
        found[check.check_id] = inputs.provenance[Stage.LIFT.value]
    return found


@pytest.mark.parametrize("overrides", [(), ROUTED_R3A])
def test_under_precise_r3a_r3b_and_r5a_alone_read_their_routed_lifts(
    make_settings: SettingsFactory, overrides: tuple[str, ...]
) -> None:
    lifts = lift_by_check(make_settings(*overrides, profile="precise"))
    assert len(lifts) == 9
    assert lifts.pop("R3a") == AREA_LIFT
    assert lifts.pop("R3b") == CONTOUR_LIFT
    assert lifts.pop("R5a") == CONTOUR_LIFT
    assert set(lifts.values()) == {"backproject"}


def test_without_routes_every_check_reads_the_main_lift(make_settings: SettingsFactory) -> None:
    settings = make_settings(profile="fast")
    assert check_routing(settings).check_routes == {}
    assert isinstance(source_for(settings), PlanSource)
    assert set(lift_by_check(settings).values()) == {"backproject"}


def test_a_route_that_resolves_to_the_main_plan_is_not_loaded_again(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(*ROUTED_R3A)
    resolve = partial(
        resolve_plan,
        providers=PLUGIN_KINDS["providers"](),
        dataset=DATASET,
        gt_stages=(Stage.LIFT,),
    )
    checks = PLUGIN_KINDS["checks"]()
    assert isinstance(routed_inputs(settings, resolve, checks, PlanSource.of), PlanSource)


def test_the_input_plans_are_the_main_plan_and_each_distinct_route_plan(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(*ROUTED_R3A, f"verification.routes.again.lift={AREA_LIFT}")
    resolve = partial(resolve_plan, providers=PLUGIN_KINDS["providers"](), dataset=DATASET)
    checks = PLUGIN_KINDS["checks"]()
    main, routes = input_plans_by_route(settings, resolve, checks)
    assert main == resolve(settings)
    assert list(routes) == ["again"]
    assert routes["again"].names[Stage.LIFT] == AREA_LIFT
    assert input_plans(settings, resolve, checks) == (main, routes["again"])


def spy(seen: dict[str, str]) -> Callable[[str], type[Check]]:
    def make(check_id: str) -> type[Check]:
        def evaluate(self: Check, inputs: CheckInputs) -> Sequence[CheckResult]:
            seen[check_id] = inputs.provenance[Stage.LIFT.value]
            return [unscored(type(self), inputs, ("a",), 0.1, 0.01, (0, 3), {})]

        def init(self: Check, params: CommonParams | None = None) -> None:
            return None

        namespace = {
            "check_id": check_id,
            "requires": frozenset(),
            "magnitude_unit": "unit",
            "Params": CommonParams,
            "__init__": init,
            "evaluate": evaluate,
        }
        return type(f"Spy{check_id}", (), namespace)

    return make


def test_the_runner_hands_each_check_its_routed_inputs(make_settings: SettingsFactory) -> None:
    seen: dict[str, str] = {}
    checks = [spy(seen)(check_id)() for check_id in ("R3a", "R1", "R4_size")]
    runner = VerificationRunner(checks, RawPolicy(), ThresholdTable.provisional({}))
    source = source_for(make_settings(*ROUTED_R3A, profile="precise"))
    report = runner.run(source, [sc.parabola(clip_id="c").clip])
    assert seen == {"R3a": AREA_LIFT, "R1": "backproject", "R4_size": "backproject"}
    assert {r.check_id: r.provenance[Stage.LIFT.value] for r in report.results} == seen


class _FailedLoader:
    """A pipeline whose every clip has a failed stage."""

    def load(self, dataset: object, clips: Sequence[ClipManifest]) -> dict[str, str]:
        return {clip.clip_id: "MissingInputError: a failed stage" for clip in clips}


def test_a_failed_route_plan_fails_only_its_routed_check(make_settings: SettingsFactory) -> None:
    seen: dict[str, str] = {}
    checks = [spy(seen)(check_id)() for check_id in ("R3a", "R1", "R4_size")]
    runner = VerificationRunner(checks, RawPolicy(), ThresholdTable.provisional({}))

    def source_of(plan: ResolvedPlan) -> InputSource:
        if plan.names[Stage.LIFT] != AREA_LIFT:
            return PlanSource.of(plan)
        return PerceivedSource(None, _FailedLoader(), InputLevel.PERCEIVED)  # type: ignore[arg-type]

    settings = make_settings(*ROUTED_R3A, profile="precise")
    resolve = partial(resolve_plan, providers=PLUGIN_KINDS["providers"](), dataset=DATASET)
    source = routed_inputs(settings, resolve, PLUGIN_KINDS["checks"](), source_of)
    report = runner.run(source, [sc.parabola(clip_id="c").clip])
    reasons = {r.check_id: r.abstain_reason for r in report.results}
    assert reasons == {"R3a": AbstainReason.MISSING_INPUT, "R1": None, "R4_size": None}
    assert seen == {"R1": "backproject", "R4_size": "backproject"}


def test_routed_inputs_must_match_the_main_clip() -> None:
    plan_source = PlanSource({Stage.LIFT: "backproject"})

    class Shifted:
        def load(self, clips: Sequence[ClipManifest]) -> Iterator[ClipInputs]:
            return plan_source.load([sc.parabola(clip_id="other").clip for _ in clips])

    routed = RoutedSource(plan_source, {"r": Shifted()}, {"R3a": "r"})
    with pytest.raises(ValueError, match="other"):
        list(routed.load([sc.parabola(clip_id="c").clip]))


SIZE_DERIVED = (
    (*ROUTE_AREA, "verification.check_routes.R4_size=area_depth"),
    (
        f"verification.routes.renamed.lift={AREA_LIFT}",
        "verification.check_routes.R4_size=renamed",
    ),
    (f"extraction.plan.lift={AREA_LIFT}",),
    (f"extraction.plan.lift={AREA_LIFT}", *ROUTED_R3A),
)


@pytest.mark.parametrize("overrides", SIZE_DERIVED)
def test_r4_size_on_a_size_derived_depth_is_refused_from_the_command_line(
    make_settings: SettingsFactory, overrides: tuple[str, ...]
) -> None:
    for profile in ("fast", "precise"):
        with pytest.raises(ConfigError, match=f"R4_size would read lift/{AREA_LIFT}"):
            source_for(make_settings(*overrides, profile=profile))


SIZE_DERIVED_TOML = (
    f'\n[verification.routes.area_depth]\nlift = "{AREA_LIFT}"\n'
    '\n[verification.check_routes]\nR4_size = "area_depth"\n'
)


@pytest.mark.parametrize("file", ["verifier/checks.toml", "local.toml"])
def test_r4_size_on_a_size_derived_depth_is_refused_from_a_config_file(
    make_settings: SettingsFactory, config_dir: Path, file: str
) -> None:
    path = config_dir / file
    path.write_text(path.read_text(encoding="utf-8") + SIZE_DERIVED_TOML, encoding="utf-8")
    # precise routes R4_size itself, which outranks a top-level route; fast reads the file's.
    with pytest.raises(ConfigError, match="R4_size would read"):
        source_for(make_settings(profile="fast"))


def test_r4_size_routed_off_a_size_derived_main_lift_reads_its_route(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(
        f"extraction.plan.lift={AREA_LIFT}",
        "verification.routes.by_depth.lift=backproject",
        "verification.check_routes.R4_size=by_depth",
    )
    lifts = lift_by_check(settings)
    assert lifts.pop("R4_size") == "backproject"
    assert set(lifts.values()) == {AREA_LIFT}


def test_every_r4_size_implementation_and_no_other_check_forbids_a_size_derived_depth() -> None:
    checks = {**PLUGIN_KINDS["checks"](), **PLUGIN_KINDS["check_variants"]()}
    forbidding = {key for key, check in checks.items() if forbids_size_derived_depth(check)}
    assert forbidding == {key for key, check in checks.items() if check.check_id == "R4_size"}
    assert size_change_checks(checks) == {"R4_size"}


def size_check(declared: bool) -> type[Check]:
    namespace: dict[str, object] = {"check_id": "R9_size", "Params": CommonParams}
    if declared:
        namespace[FORBIDS_SIZE_DERIVED_DEPTH_ATTR] = True
    return type("SizeCheck", (), namespace)


def test_the_guard_follows_the_checks_declaration_not_its_id(
    make_settings: SettingsFactory,
) -> None:
    settings = make_settings(f"extraction.plan.lift={AREA_LIFT}")
    with pytest.raises(ConfigError, match="R9_size would read"):
        source_for(settings, checks={"R9_size": size_check(declared=True)})
    assert isinstance(
        source_for(settings, checks={"R9_size": size_check(declared=False)}), PlanSource
    )


def test_only_the_area_lift_declares_a_size_derived_depth() -> None:
    providers = PLUGIN_KINDS["providers"]().values()
    assert {p.name for p in providers if derives_depth_from_size(p)} == {AREA_LIFT}


def test_an_unknown_route_is_refused(make_settings: SettingsFactory) -> None:
    with pytest.raises(ConfigError, match="unknown route"):
        check_routing(make_settings("verification.check_routes.R3a=missing"))


def test_a_route_for_an_unknown_check_id_is_refused(make_settings: SettingsFactory) -> None:
    settings = make_settings(*ROUTE_AREA, "verification.check_routes.R3A=area_depth")
    registry = PLUGIN_KINDS["checks"]()
    overrides = settings.section(CHECKS_SECTION, ChecksSettings)
    with pytest.raises(ConfigError, match=r"check_routes has unknown check ids \['R3A'\]"):
        build_checks(registry, overrides, check_routing(settings))
    with pytest.raises(ConfigError, match="R3A"):
        configured_suite(settings, registry, PLUGIN_KINDS["policies"]())
    assert build_checks(registry, overrides, check_routing(make_settings(*ROUTED_R3A)))


def test_no_r4_size_implementation_is_routed_to_another_lift_under_either_profile(
    make_settings: SettingsFactory,
) -> None:
    every = {**PLUGIN_KINDS["checks"](), **PLUGIN_KINDS["check_variants"]()}
    sizes = [check for check in every.values() if check.check_id == "R4_size"]
    assert len(sizes) > 1
    expected: dict[str, dict[str, dict[Stage, str]]] = {
        "fast": {},
        "precise": {"R4_size": {Stage.DEPTH: "da3mono_large"}},
    }
    for profile, stages in expected.items():
        settings = make_settings(*ROUTED_R3A, profile=profile)
        assert check_routing(settings).stages_of(["R4_size"]) == stages
        (item,) = source_for(settings).load([sc.parabola(clip_id="c").clip])
        inputs = item.for_check("R4_size").inputs
        assert inputs is not None
        assert inputs.provenance[Stage.LIFT.value] != AREA_LIFT


def test_routes_enter_the_checks_hash_only_when_a_check_is_routed(
    make_settings: SettingsFactory,
) -> None:
    registry: Mapping[str, type[Check]] = plugins.build("checks")
    plain = make_settings()
    declared = make_settings(*ROUTE_AREA)
    routed = make_settings(*ROUTED_R3A)
    assert active_checks_hash(declared, registry) == active_checks_hash(plain, registry)
    assert active_checks_hash(routed, registry) != active_checks_hash(plain, registry)
    without_r3a = {key: check for key, check in registry.items() if check.check_id != "R3a"}
    assert active_checks_hash(routed, without_r3a) == active_checks_hash(plain, without_r3a)
    overrides = routed.section(CHECKS_SECTION, ChecksSettings)
    assert checks_hash(registry, overrides) == active_checks_hash(plain, registry)
    assert checks_hash(registry, overrides, check_routing(routed)) == (
        active_checks_hash(routed, registry)
    )


def test_a_route_provider_override_enters_the_routed_checks_hash_alone(
    make_settings: SettingsFactory,
) -> None:
    registry: Mapping[str, type[Check]] = plugins.build("checks")
    tuned = f"extraction.providers.lift.{AREA_LIFT}.min_rows=7"

    def hashed(*overrides: str, profile: str) -> str:
        return active_checks_hash(make_settings(*overrides, profile=profile), registry)

    assert hashed(tuned, profile="precise") != hashed(profile="precise")
    assert hashed(tuned, profile="fast") == hashed(profile="fast")
    main_tuned = "extraction.providers.lift.backproject.erode_px=2"
    assert hashed(main_tuned, profile="precise") == hashed(profile="precise")


TEST_LIFT = """
from typing import ClassVar

from physverify.extraction.providers._backproject import BackprojectLift


class RouteTestLift(BackprojectLift):
    name: ClassVar[str] = "route_test_lift"
    version: ClassVar[str] = "1"


PLUGINS = (RouteTestLift,)
"""
TEST_ROUTE = """
[verification.routes.route_test]
lift = "route_test_lift"

[verification.check_routes]
R3a = "route_test"
"""


def plugin_lift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> Providers:
    """The providers with the lift that ``source``, one plugin file, declares."""
    package = f"fx_route_{uuid.uuid4().hex[:8]}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / package / "lift_route_test.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    found = discover(package, (StageProvider,), provider_key, validate_provider)
    return {**PLUGIN_KINDS["providers"](), **found}


def test_a_new_lift_is_routed_with_one_plugin_file_and_toml_alone(
    make_settings: SettingsFactory,
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = plugin_lift(tmp_path, monkeypatch, TEST_LIFT)
    local = config_dir / "local.toml"
    local.write_text(local.read_text(encoding="utf-8") + TEST_ROUTE, encoding="utf-8")
    settings = make_settings()
    lifts = lift_by_check(settings, providers)
    assert lifts.pop("R3a") == "route_test_lift"
    assert set(lifts.values()) == {"backproject"}


def test_a_new_size_derived_lift_is_kept_from_r4_size_by_its_declaration_alone(
    make_settings: SettingsFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = TEST_LIFT.replace(
        'version: ClassVar[str] = "1"',
        'version: ClassVar[str] = "1"\n    derives_depth_from_size: ClassVar[bool] = True',
    )
    providers = plugin_lift(tmp_path, monkeypatch, declared)
    routed = (
        "verification.routes.route_test.lift=route_test_lift",
        "verification.check_routes.R4_size=route_test",
    )
    with pytest.raises(ConfigError, match="R4_size would read lift/route_test_lift"):
        source_for(make_settings(*routed), providers)
