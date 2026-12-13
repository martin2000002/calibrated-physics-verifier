"""The f3_collision flight recipe of the second run's R3b extensions: the pair collides 0.80 to
1.05 m up instead of 0.35 to 0.6 m, so R3b image_relspeed reads its after side before either ball
reaches the floor. The recipe is a ``[dataset.families.f3_collision]`` override; the committed
settings keep the old recipe."""

from __future__ import annotations

from typing import Any

import pytest

from physverify.checks._base import CheckInputs
from physverify.checks.variants.r3b_image_relspeed import RelSpeedCheck, RelSpeedParams
from physverify.schema.checks import AbstainReason, CheckResult, InputLevel
from physverify.schema.clip import ClipManifest, Split, TimeSource
from physverify.schema.provenance import GROUND_TRUTH
from physverify.schema.scene import SceneSpec
from physverify.schema.stages import STAGE_ORDER, Stage
from physverify.synth.families.f3_collision import NAME, Params
from physverify.synth.generate import base_scene, split_of
from physverify.synth.gt.camera import camera_contacts, camera_states
from physverify.synth.placement import spec_world_from_camera
from physverify.synth.plan import ScenePlan, scene_id_of
from physverify.synth.settings import DatasetSettings, family_params

FLIGHT_RECIPE = {"collision_height_range": (0.80, 1.05)}
OLD_HEIGHTS = (0.35, 0.6)
INDICES = range(12)
TRUTH = {Stage.CONTACTS.value: GROUND_TRUTH, Stage.LIFT.value: GROUND_TRUTH}
# The recipe draws the same scene and only throws the balls harder (same start, higher meeting).
SHARED_FIELDS = ("object_id", "extents", "mass", "friction", "restitution", "color")


def with_recipe(ds: DatasetSettings, recipe: dict[str, Any]) -> DatasetSettings:
    return DatasetSettings.model_validate({**ds.model_dump(), "families": {NAME: recipe}})


def scenes(ds: DatasetSettings, families: Any, priors: dict[str, Any]) -> list[SceneSpec]:
    return [
        base_scene(
            ScenePlan(scene_id_of(NAME, i), NAME, i, split_of(ds, NAME, i)),
            families[NAME],
            ds,
            priors,
        )
        for i in INDICES
    ]


def oracle_r3b(scene: SceneSpec, bank: Any) -> list[CheckResult]:
    """R3b image_relspeed on the exact clean truth of ``scene`` in its camera frame."""
    clip = bank.of_scene(scene)
    world_from_camera = spec_world_from_camera(scene.camera)
    manifest = ClipManifest(
        dataset="kubric_synthetic",
        clip_id=scene.scene_id,
        split=Split.EVAL,
        video_path=scene.scene_id,
        n_frames=scene.n_frames,
        width=int(scene.resolution[0]),
        height=int(scene.resolution[1]),
        container_fps=float(scene.frame_rate),
        seconds_per_frame=1.0 / scene.frame_rate,
        time_source=TimeSource.GROUND_TRUTH,
        gt_stages=STAGE_ORDER,
    )
    inputs = CheckInputs(
        clip=manifest,
        states=camera_states(clip.states, world_from_camera),
        contacts=camera_contacts(clip.contacts, world_from_camera),
        scale=None,
        input_level=InputLevel.ORACLE,
        provenance=TRUTH,
        scene=scene,
    )
    return RelSpeedCheck(RelSpeedParams()).evaluate(inputs)


def rows_after(result: CheckResult) -> int:
    return int(result.details["rows_after"])


def test_the_committed_settings_keep_the_old_recipe(
    ds: DatasetSettings, families: Any, priors: dict[str, Any]
) -> None:
    assert NAME not in ds.families
    assert Params.model_fields["collision_height_range"].default == OLD_HEIGHTS
    assert family_params(families[NAME], ds, priors).collision_height_range == OLD_HEIGHTS


def test_the_recipe_only_throws_the_same_balls_higher(
    ds: DatasetSettings, families: Any, priors: dict[str, Any]
) -> None:
    old = scenes(ds, families, priors)
    new = scenes(with_recipe(ds, FLIGHT_RECIPE), families, priors)
    for a, b in zip(old, new, strict=True):
        assert b.seed == a.seed
        for x, y in zip(a.objects, b.objects, strict=True):
            assert {f: getattr(y, f) for f in SHARED_FIELDS} == {
                f: getattr(x, f) for f in SHARED_FIELDS
            }
            assert y.position == pytest.approx(x.position, abs=1e-12)
            assert y.velocity[2] > x.velocity[2]


def test_every_flight_impact_keeps_its_after_side(
    ds: DatasetSettings, families: Any, priors: dict[str, Any], bank: Any
) -> None:
    need = RelSpeedParams().post_min_rows
    for scene in scenes(with_recipe(ds, FLIGHT_RECIPE), families, priors):
        results = oracle_r3b(scene, bank)
        assert results, scene.scene_id
        for result in results:
            assert result.abstain_reason is None, (scene.scene_id, result.details)
            assert rows_after(result) >= need, (scene.scene_id, result.details)


def test_the_old_recipe_loses_the_after_side_to_the_floor(
    ds: DatasetSettings, families: Any, priors: dict[str, Any], bank: Any
) -> None:
    results = [r for s in scenes(ds, families, priors) for r in oracle_r3b(s, bank)]
    short = [r for r in results if r.abstain_reason is AbstainReason.TOO_FEW_FRAMES]
    assert len(short) >= 0.75 * len(results)
