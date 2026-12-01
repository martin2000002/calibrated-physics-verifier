"""R5a image_gravity: the ballistic pieces of a clip's flights. A flight's image track is moved
from the silhouette centre to the centre's projection and taken apart where the track says one
parabola ends (image_kinks); every piece is then held to the clip's floor and dropped when no tilt
fits it, when the gravity-free line fits it as well or when its own residual exceeds the floor by
``bad_piece_sigmas``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from physverify.physics.measures.image_ballistics import (
    PIECE_UNKNOWNS,
    FloatArray,
    GravityFrame,
    Track,
    Vec,
    linear_fit,
)
from physverify.physics.measures.image_kinks import LINE_UNKNOWNS, START, line_rss, segment
from physverify.physics.measures.image_tilts import OwnFit, PieceRules, f_ratio, own_fit

_SILHOUETTE_ITERATIONS = 2
NO_FIT = "no_fit"
MISFIT = "misfit"
NO_GRAVITY = "line"
"""Why a piece goes: no tilt keeps it in front of the camera, its own residual exceeds the floor,
the gravity-free line fits it as well."""
Drop = tuple[int, str]


@dataclass(frozen=True, eq=False)
class Piece:
    """A piece of flight ``flight`` of object ``index``, its own fit and its ``join`` to the
    previous piece of the flight (image_kinks.Segment)."""

    index: int
    flight: int
    track: Track
    own: OwnFit
    join: str


@dataclass(frozen=True, eq=False)
class PieceSet:
    """The clip's pieces, the object index and reason of each piece dropped, the rows the
    segmentation set aside and the residual floor the pieces were held to: the median own sigma
    over the segments, at least the pixel floor."""

    pieces: list[Piece]
    dropped: tuple[Drop, ...]
    rows_aside: int
    floor: float


def falls(track: Track, own: OwnFit, floor: float, rules: PieceRules) -> bool:
    """Whether gravity shows in the piece: its ballistic fit against the constant-velocity line
    (PIECE_UNKNOWNS - LINE_UNKNOWNS extra unknowns), F > ``kink_f_min``."""
    dof = 2 * track.n - PIECE_UNKNOWNS
    extra = PIECE_UNKNOWNS - LINE_UNKNOWNS
    return f_ratio(line_rss(track), own.fit.rss, extra, dof, floor) > rules.kink_f_min


def _why_dropped(track: Track, own: OwnFit | None, floor: float, rules: PieceRules) -> str | None:
    if own is None:
        return NO_FIT
    if own.sigma > rules.bad_piece_sigmas * floor:
        return MISFIT
    return None if falls(track, own, floor, rules) else NO_GRAVITY


def silhouette_corrected(track: Track, radius: FloatArray, d: Vec) -> Track:
    """Rows whose centre is the sphere's image (silhouette) centre moved to the projection of its
    centre. At angle theta from the optical axis, a sphere of apparent half-angle alpha has its
    silhouette centre at tan(theta) cos^2(theta) / (cos^2(theta) - sin^2(alpha)) from the
    principal point, outward of the centre's tan(theta). ``radius`` is the lift's radius over its
    depth per row (NaN where no such centre): the circle a contour lift fits has a radius between
    the silhouette's semi-axes tan(alpha) / cos(theta) and tan(alpha) / cos^2(theta), so tan(alpha)
    is read as radius cos^1.5(theta). The sphere's radius is the median over rows of the fitted
    distance times sin(alpha), and sin(alpha) = R / distance on each row."""
    has = np.isfinite(radius)
    if not bool(np.any(has)):
        return track
    u0, u = track.u, track.u
    for _ in range(_SILHOUETTE_ITERATIONS):
        fit = linear_fit(Track(track.tau, u, track.rows), d)
        if fit is None:
            return track
        distance = np.linalg.norm(fit.points, axis=1)
        cos2 = 1.0 / (1.0 + np.sum(u**2, axis=1))
        tan_alpha = radius * cos2**0.75
        sin_alpha = tan_alpha / np.sqrt(1.0 + tan_alpha**2)
        sphere = float(np.median((distance * sin_alpha)[has]))
        sin2 = (sphere / distance) ** 2
        scale = np.where(has, cos2 / (cos2 - sin2), 1.0)
        if not bool(np.all(np.isfinite(scale) & (scale >= 1.0))):
            return track
        u = u0 / scale[:, None]
    return Track(track.tau, u, track.rows)


@dataclass(frozen=True, eq=False)
class FlightTrack:
    """The corrected track of flight ``flight`` of object ``index``, the join of its first piece
    (``start``, or ``contact`` when the flight was cut from the previous one at a jump) and whether
    it ends at a contact (cut from the next one)."""

    index: int
    flight: int
    track: Track
    join: str = START
    contact_after: bool = False


def build_pieces(
    flights: Sequence[FlightTrack], frame: GravityFrame, psi: float, rules: PieceRules
) -> PieceSet:
    """Take every flight apart at ``psi`` and hold the pieces to the clip's floor (the median own
    sigma of the segments, at least the pixel floor): drop a piece with no fit, one the
    gravity-free line fits as well, or one whose own sigma exceeds ``bad_piece_sigmas`` times the
    floor."""
    raw = [
        (f, s)
        for f in flights
        for s in segment(f.track, frame, psi, rules, f.join, f.contact_after)
    ]
    owns = [own_fit(s.track, frame, psi, rules) for _, s in raw]
    sigmas = [own.sigma for own in owns if own is not None and math.isfinite(own.sigma)]
    floor = max(float(np.median(sigmas)), rules.floor) if sigmas else rules.floor
    kept: list[Piece] = []
    dropped: tuple[Drop, ...] = ()
    for (flight, seg), own in zip(raw, owns, strict=True):
        reason = _why_dropped(seg.track, own, floor, rules)
        if own is None or reason is not None:
            dropped += ((flight.index, reason or NO_FIT),)
            continue
        kept.append(Piece(flight.index, flight.flight, seg.track, own, seg.join))
    aside = sum(f.track.n for f in flights) - sum(s.track.n for _, s in raw)
    return PieceSet(kept, dropped, aside, floor)
