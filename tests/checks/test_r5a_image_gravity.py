import math
from collections.abc import Sequence
from dataclasses import replace

import check_scenarios as sc
import numpy as np
import pytest
from settings_factory import SettingsFactory

from physverify.app import plugins
from physverify.checks.r5a_fall_shape import FallShapeCheck
from physverify.checks.variants.r5a_image_gravity import (
    ImageGravityCheck,
    ImageGravityParams,
    standardized,
)
from physverify.physics.measures.image_ballistics import (
    Contrast,
    GravityFrame,
    Track,
    ballistic_points,
    contrast,
    joint_fit,
    project,
)
from physverify.physics.measures.image_kinks import line_rss, switch_rss
from physverify.physics.measures.image_pieces import silhouette_corrected
from physverify.schema.checks import AbstainReason, CheckResult
from physverify.schema.constants import STANDARD_GRAVITY
from physverify.schema.states import PrimitiveKind

G = STANDARD_GRAVITY
WORLD_X = np.array([1.0, 0.0, 0.0])
WORLD_Y = np.array([0.0, 1.0, 0.0])
"""The line of sight of ``sc.camera()`` at pitch 0."""
Z_CLEAR = 10.0
"""An exact track at the pixel floor reads a switch of several degrees far beyond any tau."""


def chord(degrees: float) -> float:
    return 2.0 * math.sin(math.radians(abs(degrees)) / 2.0)


def tilted_gravity(degrees: float) -> np.ndarray:
    """Gravity of norm g tilted by ``degrees`` toward world x, the image x axis of ``sc.camera``."""
    theta = math.radians(degrees)
    return np.asarray(G * (math.cos(theta) * sc.DOWN + math.sin(theta) * WORLD_X))


def line_of_sight_gravity(degrees: float) -> np.ndarray:
    """Gravity of norm g tilted by ``degrees`` along the line of sight, away from the camera when
    positive."""
    theta = math.radians(degrees)
    return np.asarray(G * (math.cos(theta) * sc.DOWN + math.sin(theta) * WORLD_Y))


def flight(
    switches: Sequence[tuple[float, np.ndarray]],
    p0: Sequence[float] = (-0.5, 0.0, 1.0),
    v0: Sequence[float] = (1.0, 0.0, 3.0),
    frames: int = sc.FRAMES,
    pitch_deg: float = 0.0,
    clip_id: str = "flight",
) -> sc.Case:
    """One ball in free flight whose acceleration becomes ``a`` from native frame ``frame`` on,
    for each (frame, a) of ``switches`` (the first at frame 0), position and velocity continuous."""
    t = sc.times(frames)
    position, velocity, acceleration = np.zeros((3, frames, 3))
    p, v = np.asarray(p0, dtype=np.float64), np.asarray(v0, dtype=np.float64)
    bounds = [*(f for f, _ in switches), math.inf]
    for (start, a), end in zip(switches, bounds[1:], strict=True):
        rows = (t >= start * sc.DT) & (t < end * sc.DT)
        tau = (t[rows] - start * sc.DT)[:, None]
        position[rows] = p + v * tau + 0.5 * a * tau**2
        velocity[rows] = v + a * tau
        acceleration[rows] = a
        span = (min(end, frames) - start) * sc.DT
        p, v = p + v * span + 0.5 * a * span**2, v + a * span
    ball = sc.SceneObject(
        "ball",
        PrimitiveKind.SPHERE,
        sc.cube(2 * sc.BALL_RADIUS),
        position,
        velocity,
        acceleration,
        label="sphere",
    )
    return sc.build(clip_id, [ball], [], pitch_deg)


def switch(degrees: float, change_frame: int = 16) -> sc.Case:
    return flight([(0, G * sc.DOWN), (change_frame, tilted_gravity(degrees))], clip_id="switch")


def tilted_pair(degrees: float) -> sc.Case:
    """Two balls in free flight from t = 0, ``ball_j`` under gravity tilted by ``degrees``."""
    t = sc.times()
    balls = []
    for name, a, x in (("ball_i", G * sc.DOWN, -0.5), ("ball_j", tilted_gravity(degrees), 0.5)):
        start, v0 = np.array([x, 0.0, 1.0]), np.array([0.5, 0.0, 3.0])
        p, v, acc = sc.piecewise_ballistic(t, 0.0, start, (v0, a), (v0, a))
        balls.append(sc.SceneObject(name, PrimitiveKind.SPHERE, sc.cube(0.2), p, v, acc))
    return sc.build("tilted_pair", balls)


def run(
    case: sc.Case, params: ImageGravityParams | None = None
) -> dict[tuple[str, ...], CheckResult]:
    check = ImageGravityCheck(params or ImageGravityParams())
    return {r.subject: r for r in check.evaluate(case.inputs())}


def only(case: sc.Case, params: ImageGravityParams | None = None) -> CheckResult:
    results = run(case, params)
    assert len(results) == 1
    return next(iter(results.values()))


def assert_cut_between(result: CheckResult, first: int, cut: int, last: int) -> None:
    """The two windows of ``result`` tile [first, last] and meet at ``cut``: the row where the
    acceleration changes lies on both parabolas, so it may close the first piece or open the
    second."""
    (a_lo, a_hi), (b_lo, b_hi) = (tuple(w) for w in result.details["windows"])
    assert (a_lo, b_hi) == (first, last)
    assert b_lo == a_hi + 1
    assert a_hi in (cut - 1, cut)


def assert_no_contrast(result: CheckResult, chord_abs: float = 1e-4, z_max: float = 1e-3) -> None:
    """The chord of ``result`` is zero to ``chord_abs``, its standardized contrast to ``z_max``."""
    assert result.details["accel_rel_diff_estimated"] == pytest.approx(0.0, abs=chord_abs)
    assert result.magnitude <= z_max
    assert result.sigma == 1.0


def assert_contrast(result: CheckResult, degrees: float, chord_abs: float = 1e-5) -> None:
    """``result`` reads the chord of ``degrees`` and reports its standardized contrast."""
    estimated = result.details["accel_rel_diff_estimated"]
    assert estimated == pytest.approx(chord(degrees), abs=chord_abs)
    assert result.sigma == 1.0
    ratio = abs(result.details["dphi_deg"]) / result.details["dphi_sigma_deg"]
    assert result.magnitude == pytest.approx(ratio)
    assert result.magnitude > Z_CLEAR


def test_it_is_the_selectable_image_gravity_variant_of_r5a(make_settings: SettingsFactory) -> None:
    variant = plugins.build("check_variants")["R5a/image_gravity"]
    assert variant is ImageGravityCheck
    assert variant.requires == FallShapeCheck.requires
    assert variant.magnitude_unit == "tilt_z"
    assert variant.replaced_unit == variant.perturbation_unit == FallShapeCheck.magnitude_unit
    assert variant.perturbation_estimate == "accel_rel_diff_estimated"
    chosen = plugins.configured("checks", make_settings("check_variants.R5a=image_gravity"))
    assert chosen["R5a"] is ImageGravityCheck
    assert (
        plugins.configured("checks", make_settings(profile="precise"))["R5a"] is ImageGravityCheck
    )
    assert plugins.configured("checks", make_settings(profile="fast"))["R5a"] is FallShapeCheck


def test_a_free_fall_reads_no_tilt_and_a_switch_its_standardized_contrast() -> None:
    fall = only(sc.parabola(pitch_deg=25.0))
    assert_no_contrast(fall, chord_abs=1e-5)
    assert 0.0 < fall.details["accel_rel_diff_sigma"] < 1e-3
    assert fall.details["mode"] == "split"
    turned = only(switch(10.0, change_frame=16))
    assert_contrast(turned, 10.0)
    assert 0.0 < turned.details["accel_rel_diff_sigma"] < 0.05
    assert turned.details["mode"] == "consecutive"
    assert turned.details["join"] == "switch"
    assert turned.details["rows_set_aside"] == 0
    assert_cut_between(turned, 0, 16, 31)
    assert turned.frame_span == (0, 31)


def test_a_change_of_the_norm_of_g_alone_is_not_a_change_of_direction() -> None:
    result = only(sc.parabola(g_after=1.3 * G, change_frame=18))
    assert_no_contrast(result)


def test_the_largest_standardized_contrast_of_an_object_is_reported() -> None:
    switches = [(0, G * sc.DOWN), (10, tilted_gravity(10.0)), (22, tilted_gravity(11.0))]
    result = only(flight(switches))
    assert result.details["fit_pieces"] == 3
    assert_contrast(result, 10.0, chord_abs=1e-4)
    assert_cut_between(result, 0, 10, result.frame_span[1])
    assert result.frame_span[1] in (21, 22)


def test_a_mis_stated_gravity_within_the_image_column_is_absorbed_by_the_shared_tilt() -> None:
    case = sc.parabola()
    gravity = case.states.gravity_dir
    rotated = sc.camera(5.0).vector(sc.DOWN)  # the true gravity, seen 5 degrees off in pitch
    assert math.degrees(math.acos(float(gravity @ rotated))) == pytest.approx(5.0, abs=1e-9)
    result = only(replace(case, states=replace(case.states, gravity_dir=rotated)))
    assert abs(result.details["psi_deg"]) == pytest.approx(5.0, abs=0.05)
    assert_no_contrast(result)


@pytest.mark.parametrize("degrees", [5.0, -10.0, 10.0, 20.0])
def test_a_turn_along_the_line_of_sight_is_read_at_a_fraction_of_its_chord_or_not_at_all(
    degrees: float,
) -> None:
    """Only the tilt toward the image x axis is contrasted. A turn toward or away from the camera
    reaches the image through perspective alone: an apparent tilt about a quarter of the turn in
    this scene (5 degrees away, 10 toward), or rows after the turn that no piece fits and are set
    aside (10 and 20 degrees away). The same turn toward the image x axis is read exactly, so the
    power measured on image-plane tilts is an upper bound for turns of arbitrary direction."""
    along = only(flight([(0, G * sc.DOWN), (16, line_of_sight_gravity(degrees))]))
    assert along.details["accel_rel_diff_estimated"] < 0.3 * chord(degrees)
    assert along.sigma == 1.0
    assert_contrast(only(switch(degrees, change_frame=16)), degrees)


def test_noise_keeps_a_free_fall_within_its_sigma_and_is_read_from_the_track() -> None:
    noisy = sc.jittered(sc.with_sigma(sc.parabola(), position=0.002), 0.002, seed=3)
    result = only(noisy)
    # 2 mm at 4 m with a 500 px focal is a quarter pixel per axis.
    assert 0.12 < result.details["sigma_u_px"] < 0.5
    assert result.magnitude < 4.0
    assert result.sigma == 1.0
    assert result.details["accel_rel_diff_sigma"] > 1e-3


def test_a_pair_reads_the_tilt_between_the_first_pieces_of_two_balls() -> None:
    results = run(tilted_pair(8.0))
    assert set(results) == {("ball_i",), ("ball_j",), ("ball_i", "ball_j")}
    pair = results[("ball_i", "ball_j")]
    assert_contrast(pair, 8.0)
    assert pair.details["mode"] == "pair"
    assert_no_contrast(results[("ball_i",)], chord_abs=1e-5)
    assert_no_contrast(results[("ball_j",)], chord_abs=1e-5)


def test_a_track_no_bounded_tilt_fits_is_ill_conditioned() -> None:
    sideways = flight([(0, G * WORLD_X)], v0=(-1.0, 0.0, 0.5), clip_id="sideways")
    result = only(sideways)
    assert result.abstain_reason is AbstainReason.ILL_CONDITIONED
    assert result.details["pieces_dropped"] >= 1


def test_without_a_camera_the_pixel_floor_has_no_scale() -> None:
    check = ImageGravityCheck(ImageGravityParams())
    (result,) = check.evaluate(sc.bare_inputs(sc.parabola()))
    assert result.abstain_reason is AbstainReason.UNKNOWN_UNCERTAINTY
    assert result.details["missing"] == "camera"


def test_without_a_gravity_direction_or_a_long_flight_it_abstains_as_v1_does() -> None:
    case = sc.parabola()
    unknown = replace(case, states=replace(case.states, gravity_dir=np.full(3, np.nan)))
    assert only(unknown).abstain_reason is AbstainReason.MISSING_INPUT
    short = only(case, ImageGravityParams(min_flight_s=100.0))
    assert short.abstain_reason is AbstainReason.TOO_FEW_FRAMES
    assert short.details["min_flight_rows"] > short.details["longest_rows"]


def test_silhouette_centres_are_moved_back_to_the_projection_of_the_centre() -> None:
    case = sc.parabola()
    points = np.asarray(case.states.position[:, 0], dtype=np.float64)
    true = project(points)
    radius, distance = sc.BALL_RADIUS, np.linalg.norm(points, axis=1)
    cos2 = 1.0 / (1.0 + np.sum(true**2, axis=1))
    silhouette = true * (cos2 / (cos2 - (radius / distance) ** 2))[:, None]
    tau = np.asarray(case.states.t, dtype=np.float64)
    track = Track(tau, silhouette, np.arange(tau.size, dtype=np.int64))
    corrected = silhouette_corrected(track, radius / points[:, 2], case.states.gravity_dir)
    before = float(np.max(np.linalg.norm(silhouette - true, axis=1)))
    after = float(np.max(np.linalg.norm(corrected.u - true, axis=1)))
    assert before > 2e-5
    assert after < before / 10.0


def test_the_check_corrects_the_silhouette_where_the_lift_found_image_centres() -> None:
    case = sc.parabola()
    states = case.states
    points = np.asarray(states.position[:, 0], dtype=np.float64)
    cos2 = 1.0 / (1.0 + np.sum(project(points) ** 2, axis=1))
    scale = cos2 / (cos2 - (sc.BALL_RADIUS / np.linalg.norm(points, axis=1)) ** 2)
    displaced = points.copy()
    displaced[:, :2] *= scale[:, None]
    method = np.full((sc.FRAMES, 1), "circle")
    moved = replace(states, position=displaced[:, None, :], centre_method=method)
    result = only(replace(case, states=moved))
    assert_no_contrast(result, chord_abs=2e-4, z_max=1.0)


def test_the_joint_fit_recovers_the_tilts_of_exact_tracks() -> None:
    frame = GravityFrame.of([0.0, 1.0, 0.0])
    assert np.allclose(frame.direction(0.0, 0.0), frame.d0)
    assert np.allclose([frame.d0 @ frame.e1, frame.d0 @ frame.e2, frame.e1 @ frame.e2], 0.0)
    tau = np.arange(12) / 24.0
    psi, phis = math.radians(3.0), (0.0, math.radians(7.0))
    tracks = []
    for k, phi in enumerate(phis):
        p0, v0 = np.array([-0.4 + k, 0.5, 4.0]), np.array([1.0, -3.0, 0.5])
        points = ballistic_points(tau, p0, v0, frame.direction(phi, psi))
        tracks.append(Track(tau, project(points), np.arange(12, dtype=np.int64)))
    fit = joint_fit(tracks, frame, 0.0, [0.0, 0.0], math.radians(30), math.radians(45), 4e-5)
    assert fit is not None
    assert fit.psi == pytest.approx(psi, abs=1e-6)
    assert fit.phi == pytest.approx(phis, abs=1e-6)
    assert fit.sigma_u == pytest.approx(4e-5)
    pair = contrast(fit, 0, 1)
    assert pair.dphi == pytest.approx(-math.radians(7.0), abs=1e-6)
    assert pair.magnitude == pytest.approx(chord(7.0), abs=1e-6)
    assert 1e-4 < pair.sigma < 0.01


def test_a_contrast_without_a_sigma_has_no_standardized_magnitude() -> None:
    assert standardized(Contrast(0.1, 0.05)) == pytest.approx(2.0)
    assert standardized(Contrast(-0.1, 0.05)) == pytest.approx(2.0)
    assert standardized(Contrast(0.1, 0.0)) is None
    assert standardized(Contrast(0.0, 0.0)) is None


def bounce_without_records() -> sc.Case:
    """v1's bounce at frame 15.4 with its IMPACT record withheld, as the perceived chain has it."""
    case = sc.bounce()
    return replace(case, contacts=replace(case.contacts, records=()))


def assert_contact_margin(result: CheckResult) -> None:
    """The two pieces around the bounce leave the rows next to it (15 and 16) aside and agree on
    the gravity direction."""
    assert result.details["mode"] == "consecutive"
    assert result.details["join"] == "contact"
    (a_lo, a_hi), (b_lo, b_hi) = (tuple(w) for w in result.details["windows"])
    assert (a_lo, b_hi) == (0, 31)
    assert a_hi <= 14
    assert b_lo >= 17
    assert result.details["rows_set_aside"] >= 2
    assert_no_contrast(result)


def test_a_bounce_without_records_is_two_flights_meeting_at_a_contact() -> None:
    assert_contact_margin(only(bounce_without_records()))


def test_a_bounce_within_one_flight_is_a_kink_whose_velocity_is_discontinuous() -> None:
    assert_contact_margin(only(bounce_without_records(), ImageGravityParams(jump_gate=1e9)))


def test_rows_no_piece_fits_are_a_stub_and_set_aside() -> None:
    case = sc.parabola()
    position = np.array(case.states.position, dtype=np.float64)
    position[0, 0, 0] += 0.01
    position[30:, 0, 0] += 0.01
    result = only(replace(case, states=replace(case.states, position=position)))
    windows = result.details["windows"]
    assert (min(w[0] for w in windows), max(w[1] for w in windows)) == (1, 29)
    assert result.details["rows_set_aside"] == 3
    assert_no_contrast(result)


def test_an_object_whose_image_track_is_a_line_does_not_fall() -> None:
    """A ball pushed sideways at 2 m/s^2 with no gravity: v1 sees a drop in 3D, the image a straight
    line that the gravity-free model fits better than any bounded gravity direction."""
    pushed = flight([(0, 2.0 * WORLD_X)], p0=(-0.8, 0.0, 1.0), v0=(0.3, 0.0, 0.0), clip_id="push")
    result = only(pushed)
    assert result.abstain_reason is AbstainReason.ILL_CONDITIONED
    assert set(result.details["drops"]) == {"line"}
    assert result.details["clip_pieces"] == 0


def test_halves_at_the_tilt_bound_are_no_candidate() -> None:
    kink = flight([(0, tilted_gravity(-1.0)), (16, tilted_gravity(1.0))], clip_id="kink")
    result = only(kink, ImageGravityParams(floor_px=3.0, phi_max_deg=0.6))
    assert result.abstain_reason is AbstainReason.ILL_CONDITIONED
    assert result.details["clip_pieces"] == 1
    assert result.details["pieces_dropped"] == 0


def test_the_line_and_switch_models_fit_what_they_describe_and_nothing_else() -> None:
    tau = np.arange(24) / 24.0
    rows = np.arange(24, dtype=np.int64)
    p0, v0 = np.array([-0.4, 0.5, 4.0]), np.array([1.0, -3.0, 0.5])
    line = Track(tau, project(p0[None] + v0[None] * tau[:, None]), rows)
    assert line_rss(line) == pytest.approx(0.0, abs=1e-9)
    frame = GravityFrame.of([0.0, 1.0, 0.0])
    fall = Track(tau, project(ballistic_points(tau, p0, v0, frame.d0)), rows)
    assert line_rss(fall) > 1e-3
    switched = switch(6.0, change_frame=12)
    u = np.asarray(switched.states.position[:, 0, :2] / switched.states.position[:, 0, 2:])
    track = Track(np.asarray(switched.states.t), u, np.arange(sc.FRAMES, dtype=np.int64))
    frame = GravityFrame.of(switched.states.gravity_dir)
    window = (float(track.tau[11]), float(track.tau[12]))
    rss = switch_rss(track, frame, 0.0, (0.0, 0.0), window, math.radians(45.0))
    assert rss is not None
    assert rss < 1e-9
    whole = switch_rss(track, frame, 0.0, (0.0, 0.0), window, math.radians(1e-3))
    assert whole is not None
    assert whole > 1e-5
