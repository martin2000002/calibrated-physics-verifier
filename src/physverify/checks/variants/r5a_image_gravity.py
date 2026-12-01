"""R5a image_gravity: the gravity direction read from the image tracks alone. Every ballistic
piece of the clip is fitted jointly in the image plane under one gravity (|g| known, a shared
tilt psi within the image column and a tilt phi toward the image x axis per piece); the magnitude
is the standardized contrast |dphi| / sigma between the directions of two pieces (tilt_z), and
the chord between them, v1's accel_rel_diff, goes to the details."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

from physverify.checks._base import CheckInputs, abstain, unscored
from physverify.checks.r5a_fall_shape import FallShapeCheck, FallShapeParams, FlightRows
from physverify.checks.variants._image_impulse import image_track
from physverify.physics.flights import Flight, flights_span
from physverify.physics.measures.image_ballistics import (
    MIN_ROWS,
    Contrast,
    FloatArray,
    GravityFrame,
    IntArray,
    JointFit,
    Track,
    contrast,
    joint_fit,
)
from physverify.physics.measures.image_clip_fit import ClipFit, fit_clip
from physverify.physics.measures.image_kinks import CONTACT, START
from physverify.physics.measures.image_pieces import FlightTrack, silhouette_corrected
from physverify.physics.measures.image_tilts import PieceRules
from physverify.physics.tracks import native_span
from physverify.schema.checks import AbstainReason, CheckResult
from physverify.schema.states import ObjectStateTable

Z_SIGMA = 1.0
"""A standardized contrast carries its own scale: its sigma is 1 by construction."""


class ImageGravityParams(FallShapeParams):
    """v1's flight parameters (``side_s`` is v1's split window, unused here) and the piece rules:
    ``kink_f_min`` the F every test against the piece model must exceed, ``bad_piece_sigmas`` the
    own residual over the clip's floor that drops a piece, ``floor_px`` the pixel residual no fit
    is read below (an exact track still has a sigma), the tilt bounds and the own tilt step."""

    kink_f_min: float = Field(default=12.0, gt=0.0)
    bad_piece_sigmas: float = Field(default=3.0, gt=1.0)
    floor_px: float = Field(default=0.02, gt=0.0)
    psi_max_deg: float = Field(default=30.0, gt=0.0, lt=90.0)
    phi_max_deg: float = Field(default=45.0, gt=0.0, lt=90.0)
    phi_step_deg: float = Field(default=0.5, gt=0.0)


@dataclass(frozen=True, eq=False)
class Candidate:
    contrast: Contrast
    tracks: tuple[Track, Track]
    mode: str
    fit: JointFit
    split_row: int | None = None
    join: str | None = None


class ImageGravityCheck(FallShapeCheck):
    """R5a image_gravity [tilt_z]: v1's eligible flights, read in the image plane. Each
    flight's normalized track (silhouette centres moved to the centre's projection when the lift
    found image-plane centres) is taken apart where the track says one parabola ends: a cut where
    two gravity directions fit better than one, a stub of end rows that fit no piece, and, at
    every cut, a test of whether the velocity is continuous across it (a switch of direction) or
    not (a contact, whose neighbouring rows are set aside as a declared contact's are; two flights
    cut at a position jump meet at a contact too). A piece goes when no tilt fits it, when the
    gravity-free line fits it as well or when its own residual exceeds the clip's floor. The
    pieces are then fitted jointly under one gravity, |g| fixed, with a tilt psi within the image
    column shared by the clip and a tilt phi toward the image x axis per piece. Per object, the
    candidates are the contrasts of consecutive pieces, or of the two halves of its only piece;
    per object pair, their first pieces. The reported candidate is the one of largest |dphi| /
    sigma, and that ratio is the magnitude, with sigma 1 by construction (``tilt_z``): sigma_dphi
    is propagated from the pooled residual scale (at least ``floor_px``) and the joint covariance,
    so a noisy contrast reads small rather than large. The chord between the two directions,
    2 sin(|dphi| / 2), is v1's accel_rel_diff for accelerations of one norm and goes to the
    details, with its own sigma, as the estimate of the injected perturbation. The depth never
    enters, and a change of |g| alone is invisible to it (R5b's question). Abstains
    ILL_CONDITIONED when the shared tilt sits at its bound, no joint fit holds, the object's
    pieces all went or the chosen contrast has no sigma, UNKNOWN_UNCERTAINTY without a camera
    (the pixel floor has no image scale) and MISSING_INPUT without a gravity direction."""

    variant: ClassVar[str] = "image_gravity"
    version: ClassVar[str] = "3"
    magnitude_unit: ClassVar[str] = "tilt_z"
    replaced_unit: ClassVar[str] = FallShapeCheck.magnitude_unit
    perturbation_unit: ClassVar[str] = "accel_rel_diff"
    perturbation_estimate: ClassVar[str] = "accel_rel_diff_estimated"
    Params: ClassVar[type[BaseModel]] = ImageGravityParams
    params: ImageGravityParams

    def __init__(self, params: BaseModel) -> None:
        self.params = ImageGravityParams.model_validate(params)

    def evaluate(self, inputs: CheckInputs) -> list[CheckResult]:
        if inputs.contacts is None:
            raise ValueError(f"{self.check_id} requires contacts")
        states, contacts = inputs.states, inputs.contacts
        rows = FlightRows.of(self.params, inputs.row_seconds)
        falls = {i: self._falls(states, contacts, i) for i in range(states.n_objects)}
        eligible = {i: f for i, f in falls.items() if f}
        if not eligible:
            return []
        if not bool(np.all(np.isfinite(states.gravity_dir))):
            missing: dict[str, object] = {"missing": "gravity_dir"}
            return self._abstain_all(inputs, eligible, AbstainReason.MISSING_INPUT, missing)
        if inputs.camera is None:
            missing = {"missing": "camera", "floor_px": self.params.floor_px}
            return self._abstain_all(inputs, eligible, AbstainReason.UNKNOWN_UNCERTAINTY, missing)
        focal = float(inputs.camera.K[0, 0])
        rules = self._rules(rows, focal)
        frame = GravityFrame.of(states.gravity_dir)
        long = {i: [f for f in fl if f.present >= rows.min_flight] for i, fl in eligible.items()}
        tracks = self._flight_tracks(states, eligible, long, frame)
        clip = fit_clip(tracks, frame, rules, *self._bounds())
        results = [
            self._object_fit(inputs, i, eligible[i], long[i], rows, clip, frame, rules, focal)
            for i in eligible
        ]
        results += self._pairs(inputs, long, clip, rules, focal)
        return results

    def _rules(self, rows: FlightRows, focal: float) -> PieceRules:
        p = self.params
        return PieceRules(
            min_rows=max(rows.min_flight, MIN_ROWS),
            kink_f_min=p.kink_f_min,
            bad_piece_sigmas=p.bad_piece_sigmas,
            floor=p.floor_px / focal,
            phi_max=math.radians(p.phi_max_deg),
            phi_step=math.radians(p.phi_step_deg),
        )

    def _bounds(self) -> tuple[float, float]:
        return math.radians(self.params.psi_max_deg), math.radians(self.params.phi_max_deg)

    def _flight_tracks(
        self,
        states: ObjectStateTable,
        eligible: Mapping[int, Sequence[Flight]],
        long: Mapping[int, Sequence[Flight]],
        frame: GravityFrame,
    ) -> list[FlightTrack]:
        """The corrected track of every long flight. Two flights of an object that meet at a row
        were cut at a position jump (physics.flights), a contact: the later flight's first piece
        joins at a contact and the earlier one ends at one (the segmentation sets the margin a
        declared contact gets aside on each side)."""
        out = []
        for i, fl in long.items():
            for j, f in enumerate(fl):
                before = any(g.hi == f.lo for g in eligible[i])
                after = any(g.lo == f.hi for g in eligible[i])
                track = self._track(states, f, frame)
                out.append(FlightTrack(i, j, track, CONTACT if before else START, after))
        return out

    def _track(self, states: ObjectStateTable, flight: Flight, frame: GravityFrame) -> Track:
        u = image_track(states, flight.index)[flight.rows]
        seen = np.all(np.isfinite(u), axis=1)
        rows = flight.rows[seen]
        track = Track(states.t[rows] - states.t[rows[0]], u[seen], rows)
        return silhouette_corrected(track, _radius(states, flight.index, rows), frame.d0)

    def _ill_conditioned(self, clip: ClipFit) -> bool:
        return clip.fit is None or clip.fit.at_bound(self._bounds()[0])

    def _object_fit(
        self,
        inputs: CheckInputs,
        index: int,
        flights: Sequence[Flight],
        long: Sequence[Flight],
        rows: FlightRows,
        clip: ClipFit,
        frame: GravityFrame,
        rules: PieceRules,
        focal: float,
    ) -> CheckResult:
        states = inputs.states
        subject = (str(states.object_ids[index]),)
        span = flights_span(states.frame_index, flights)
        if not long:
            details = _too_short(flights, rows)
            return abstain(type(self), inputs, subject, AbstainReason.TOO_FEW_FRAMES, span, details)
        if self._ill_conditioned(clip):
            reason, details = AbstainReason.ILL_CONDITIONED, self._clip_details(clip, focal)
            return abstain(type(self), inputs, subject, reason, span, details)
        own = clip.of_object(index)
        candidates = [self._consecutive(clip, a, b) for a, b in itertools.pairwise(own)]
        halves_failed = False
        if len(own) == 1 and clip.pieces[own[0]].track.n >= 2 * rules.min_rows:
            halves = self._halves(clip, own[0], frame, rules)
            halves_failed = halves is None
            candidates += [halves] if halves is not None else []
        if not candidates:
            reason = (
                AbstainReason.ILL_CONDITIONED
                if clip.lost_a_piece(index) or halves_failed
                else AbstainReason.TOO_FEW_FRAMES
            )
            details = self._clip_details(clip, focal) | _too_short(flights, rows)
            return abstain(type(self), inputs, subject, reason, span, details)
        return self._scored_fit(inputs, subject, _most_significant(candidates), clip, focal)

    def _consecutive(self, clip: ClipFit, a: int, b: int) -> Candidate:
        assert clip.fit is not None
        tracks = (clip.pieces[a].track, clip.pieces[b].track)
        join = clip.pieces[b].join
        return Candidate(contrast(clip.fit, a, b), tracks, "consecutive", clip.fit, join=join)

    def _halves(
        self, clip: ClipFit, k: int, frame: GravityFrame, rules: PieceRules
    ) -> Candidate | None:
        """The object's only piece split at its middle row and refitted with the rest of the clip;
        None when that fit fails or sits at a tilt bound."""
        assert clip.fit is not None
        piece = clip.pieces[k]
        half = piece.track.n // 2
        left, right = piece.track.part(0, half), piece.track.part(half, piece.track.n)
        halves = [(p.track, p.own.phi) for p in clip.pieces]
        halves[k : k + 1] = [(left, piece.own.phi), (right, piece.own.phi)]
        tracks, phi0 = [t for t, _ in halves], [f for _, f in halves]
        psi_max, phi_max = self._bounds()
        fit = joint_fit(tracks, frame, clip.fit.psi, phi0, psi_max, phi_max, rules.floor)
        if fit is None or fit.at_bound(psi_max) or bool(np.any(fit.phi_at_bound(phi_max))):
            return None
        return Candidate(contrast(fit, k, k + 1), (left, right), "split", fit, int(right.rows[0]))

    def _pairs(
        self,
        inputs: CheckInputs,
        long: Mapping[int, Sequence[Flight]],
        clip: ClipFit,
        rules: PieceRules,
        focal: float,
    ) -> list[CheckResult]:
        """The first pieces of two objects; an ill-conditioned clip abstains every pair of objects
        with a long flight."""
        states = inputs.states
        out = []
        if self._ill_conditioned(clip):
            reason, details = AbstainReason.ILL_CONDITIONED, self._clip_details(clip, focal)
            for a, b in itertools.combinations([i for i, fl in long.items() if fl], 2):
                subject = (str(states.object_ids[a]), str(states.object_ids[b]))
                span = flights_span(states.frame_index, [long[a][0], long[b][0]])
                out.append(abstain(type(self), inputs, subject, reason, span, details))
            return out
        assert clip.fit is not None
        firsts = {p.index: k for k, p in reversed(list(enumerate(clip.pieces)))}
        for a, b in itertools.combinations(sorted(firsts), 2):
            ka, kb = firsts[a], firsts[b]
            tracks = (clip.pieces[ka].track, clip.pieces[kb].track)
            candidate = Candidate(contrast(clip.fit, ka, kb), tracks, "pair", clip.fit)
            subject = (str(states.object_ids[a]), str(states.object_ids[b]))
            out.append(self._scored_fit(inputs, subject, candidate, clip, focal))
        return out

    def _scored_fit(
        self,
        inputs: CheckInputs,
        subject: tuple[str, ...],
        best: Candidate,
        clip: ClipFit,
        focal: float,
    ) -> CheckResult:
        fi = inputs.states.frame_index
        rows = np.concatenate([t.rows for t in best.tracks])
        span = native_span(fi, int(rows.min()), int(rows.max()))
        c = best.contrast
        details = {
            "mode": best.mode,
            "join": best.join,
            "split_frame": None if best.split_row is None else int(fi[best.split_row]),
            "windows": [native_span(fi, int(t.rows[0]), int(t.rows[-1])) for t in best.tracks],
            "dphi_deg": math.degrees(c.dphi),
            "dphi_sigma_deg": math.degrees(c.sigma),
            "psi_deg": math.degrees(best.fit.psi),
            "psi_sigma_deg": math.degrees(math.sqrt(float(best.fit.cov[0, 0]))),
            "sigma_u_px": best.fit.sigma_u * focal,
            "fit_pieces": int(best.fit.phi.size),
            "phi_deg": [math.degrees(float(p)) for p in best.fit.phi],
            self.perturbation_estimate: c.magnitude,
            "accel_rel_diff_sigma": c.magnitude_sigma,
        } | self._clip_details(clip, focal)
        z = standardized(c)
        if z is None:
            reason = AbstainReason.ILL_CONDITIONED
            return abstain(type(self), inputs, subject, reason, span, details)
        return unscored(type(self), inputs, subject, z, Z_SIGMA, span, details)

    def _clip_details(self, clip: ClipFit, focal: float) -> dict[str, Any]:
        return {
            "clip_pieces": len(clip.pieces),
            "pieces_dropped": len(clip.dropped),
            "drops": [reason for _, reason in clip.dropped],
            "rows_set_aside": clip.rows_aside,
            "floor_px": clip.floor * focal,
            "clip_psi_deg": None if clip.fit is None else math.degrees(clip.fit.psi),
            "psi_max_deg": self.params.psi_max_deg,
        }

    def _abstain_all(
        self,
        inputs: CheckInputs,
        eligible: Mapping[int, Sequence[Flight]],
        reason: AbstainReason,
        details: Mapping[str, Any],
    ) -> list[CheckResult]:
        states, fi = inputs.states, inputs.states.frame_index
        subjects = {i: (str(states.object_ids[i]),) for i in eligible}
        return [
            abstain(type(self), inputs, subjects[i], reason, flights_span(fi, fl), details)
            for i, fl in eligible.items()
        ]


def _radius(states: ObjectStateTable, index: int, rows: IntArray) -> FloatArray:
    """The lift's radius over its depth per row where the lift found an image-plane centre; NaN
    elsewhere (a lift that used its surface median throughout has no silhouette to correct)."""
    out = np.full(rows.shape[0], np.nan)
    if states.centre_method is None:
        return out
    method = np.asarray(states.centre_method[rows, index]).astype(str)
    size = np.asarray(states.size[rows, index, 0], dtype=np.float64)
    depth = np.asarray(states.position[rows, index, 2], dtype=np.float64)
    ok = (
        (method != "absent") & np.isfinite(size) & (size > 0.0) & np.isfinite(depth) & (depth > 0.0)
    )
    out[ok] = 0.5 * size[ok] / depth[ok]
    return out


def _too_short(flights: Sequence[Flight], rows: FlightRows) -> dict[str, Any]:
    return {
        "flights": len(flights),
        "longest_rows": max(f.present for f in flights),
        "min_flight_rows": rows.min_flight,
    }


def standardized(c: Contrast) -> float | None:
    """|dphi| / sigma, the magnitude of v3; None when the contrast has no sigma."""
    return abs(c.z) if math.isfinite(c.z) else None


def _most_significant(candidates: Sequence[Candidate]) -> Candidate:
    """The candidate of largest |dphi| / sigma; the first one at a tie."""
    scores = [z if (z := standardized(c.contrast)) is not None else -1.0 for c in candidates]
    return candidates[int(np.argmax(scores))]


PLUGINS = (ImageGravityCheck,)
