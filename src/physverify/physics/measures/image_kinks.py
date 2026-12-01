"""R5a image_gravity: where a flight's image track is taken apart and what each cut is. Without
declared contacts (the perceived chain brings none) the track alone has to say where one parabola
ends: a cut where two tilts fit better than one (an F test at the clip's shared psi), a stub of end
rows that fit no piece, and, at every cut, whether the velocity is continuous across it (a switch
of gravity direction, which the perturbation makes) or not (a bounce or a collision, which puts
the rows next to it aside as the mask of a declared contact does)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from physverify.physics.measures.image_ballistics import (
    LINEAR_UNKNOWNS,
    PIECE_UNKNOWNS,
    FloatArray,
    GravityFrame,
    Track,
    offset_fit,
)
from physverify.physics.measures.image_tilts import PieceRules, Tilt, best_tilt, f_ratio
from physverify.schema.constants import STANDARD_GRAVITY

CONTACT_MARGIN_ROWS = 1
"""Rows set aside on each side of a contact: the margin ``tracks.flight_mask`` gives a declared
contact window."""
SPLIT_UNKNOWNS = 2 * PIECE_UNKNOWNS
"""Two pieces each with its own tilt."""
STUB_ROW_UNKNOWNS = 2
"""A stub row is free: its two image coordinates are its own unknowns."""
SWITCH_UNKNOWNS = LINEAR_UNKNOWNS + 3
"""One (p0, v0), the tilt before and after the switch and its instant."""
LINE_UNKNOWNS = 5
"""p0_xy and v0 of a track without gravity, p0_z = 1: a projective line has no depth scale."""
START = "start"
SWITCH = "switch"
CONTACT = "contact"
_FAR = 1e3
"""Residual (normalized units) of a switch solution that puts a row behind the camera."""
_DEPTH_FLOOR = 0.1
"""The depth of a gravity-free line's last row over its first row's, at least: the bound that keeps
the line in front of the camera."""

Interval = tuple[int, int]


@dataclass(frozen=True, eq=False)
class Segment:
    """A piece of a flight track and how it joins the previous one: the first piece of a flight
    ``start`` (or ``contact`` when the flight was cut from the previous one at a position jump),
    the others ``switch`` (velocity continuous across the cut) or ``contact``."""

    track: Track
    join: str


@dataclass(frozen=True)
class Split:
    """The best way to take one track apart: the intervals kept as pieces (two for a cut, one when
    the rows outside it are a stub) and the F of that against the whole track as one piece."""

    parts: tuple[Interval, ...]
    f: float


class _Fits:
    """Own fits of the intervals of one flight track at the clip's psi, memoised."""

    def __init__(self, track: Track, frame: GravityFrame, psi: float, rules: PieceRules) -> None:
        self.track, self.frame, self.psi, self.rules = track, frame, psi, rules
        self._memo: dict[Interval, Tilt | None] = {}

    def of(self, lo: int, hi: int) -> Tilt | None:
        if (lo, hi) not in self._memo:
            part = self.track.part(lo, hi)
            self._memo[(lo, hi)] = best_tilt(part, self.frame, self.psi, self.rules)
        return self._memo[(lo, hi)]

    def rss(self, parts: Sequence[Interval]) -> float:
        """Summed own residual of the parts; inf when one of them fits no tilt."""
        fits = [self.of(lo, hi) for lo, hi in parts]
        return sum((math.inf if fit is None else fit[1].rss) for fit in fits)


def _sides(fits: _Fits, lo: int, k: int, hi: int) -> tuple[Interval, ...] | None:
    """The sides of a cut at ``k`` kept as pieces: a side shorter than ``min_rows`` is a stub when
    it ends the flight (its rows fit no piece), and otherwise makes the cut no candidate (rows next
    to a cut inside the flight belong to one of its pieces)."""
    out = []
    for (a, b), end in (((lo, k), lo == 0), ((k, hi), hi == fits.track.n)):
        if b - a >= fits.rules.min_rows:
            out.append((a, b))
        elif not end:
            return None
    return tuple(out) if out else None


def kink_split(fits: _Fits, lo: int, hi: int) -> Split | None:
    """Every row k of (lo, hi) as a cut, its sides pieces or a stub (``_sides``). The candidate of
    largest F against the whole (inf when the whole fits no tilt; the smallest residual breaks
    ties); None when no candidate fits with a positive number of degrees of freedom."""
    rules, n = fits.rules, hi - lo
    whole = fits.of(lo, hi)
    best: tuple[float, float, tuple[Interval, ...]] | None = None
    for k in range(lo + 1, hi):
        parts = _sides(fits, lo, k, hi)
        if parts is None:
            continue
        stub = n - sum(b - a for a, b in parts)
        unknowns = PIECE_UNKNOWNS * len(parts) + STUB_ROW_UNKNOWNS * stub
        dof = 2 * n - unknowns
        if dof <= 0:
            continue
        rss = fits.rss(parts)
        if not math.isfinite(rss):
            continue
        extra = unknowns - PIECE_UNKNOWNS
        f = math.inf if whole is None else f_ratio(whole[1].rss, rss, extra, dof, rules.floor)
        if best is None or (f, -rss) > (best[0], -best[1]):
            best = (f, rss, parts)
    return None if best is None else Split(best[2], best[0])


def _cuts(fits: _Fits, lo: int, hi: int) -> list[Interval]:
    """The intervals of (lo, hi) kept as pieces: cut and stubbed recursively while the best split
    has F > ``kink_f_min``."""
    split = kink_split(fits, lo, hi)
    if split is None or not split.f > fits.rules.kink_f_min:
        return [(lo, hi)]
    return [part for a, b in split.parts for part in _cuts(fits, a, b)]


def _refined(fits: _Fits, parts: Sequence[Interval]) -> list[Interval]:
    """Each cut between touching pieces moved, within them, to where the two fit best: the
    recursion places a cut while the rest of the track still holds other kinks."""
    out, m = list(parts), fits.rules.min_rows
    for _ in range(2):
        moved = False
        for i in range(len(out) - 1):
            (lo, k), (k2, hi) = out[i], out[i + 1]
            if k != k2:
                continue
            options = range(lo + m, hi - m + 1)
            best = min(options, key=lambda j: fits.rss([(lo, j), (j, hi)]))
            out[i], out[i + 1] = (lo, best), (best, hi)
            moved = moved or best != k
        if not moved:
            break
    return out


def switch_rss(
    track: Track,
    frame: GravityFrame,
    psi: float,
    tilts: tuple[float, float],
    window: tuple[float, float],
    phi_max: float,
) -> float | None:
    """Residual sum of squares of ``track`` under one (p0, v0) and a gravity direction that turns
    from tilt phi_a to phi_b at an instant t_s within ``window`` (seconds of the track), position
    and velocity continuous: P = p0 + v0 tau + (g / 2) [d_a tau^2 before t_s, d_a (2 tau t_s -
    t_s^2) + d_b (tau - t_s)^2 after]. (p0, v0) are solved linearly at each (phi_a, phi_b, t_s),
    which start at ``tilts`` and the window's middle; None when no solution keeps the track in
    front of the camera."""

    def offset(x: FloatArray) -> FloatArray:
        d_a, d_b = frame.direction(float(x[0]), psi), frame.direction(float(x[1]), psi)
        after = np.maximum(track.tau - float(x[2]), 0.0)
        a_term = (track.tau**2 - after**2)[:, None] * d_a[None]
        b_term = (after**2)[:, None] * d_b[None]
        return np.asarray(0.5 * STANDARD_GRAVITY * (a_term + b_term), dtype=np.float64)

    def residuals(x: FloatArray) -> FloatArray:
        fit = offset_fit(track, offset(x))
        return np.full(2 * track.n, _FAR) if fit is None else fit.residuals.ravel()

    x0 = np.array([*np.clip(tilts, -phi_max, phi_max), 0.5 * (window[0] + window[1])])
    lower = np.array([-phi_max, -phi_max, window[0]])
    upper = np.array([phi_max, phi_max, window[1]])
    result = least_squares(
        residuals, x0, bounds=(lower, upper), method="trf", ftol=1e-10, xtol=1e-10, max_nfev=200
    )
    fit = offset_fit(track, offset(np.asarray(result.x, dtype=np.float64)))
    return None if fit is None else fit.rss


def _is_contact(fits: _Fits, a: Interval, b: Interval) -> bool:
    """Whether the velocity is discontinuous across the boundary of the pieces ``a`` and ``b``:
    the switch model against the two free pieces, F > ``kink_f_min`` (or no switch solution)."""
    fa, fb = fits.of(*a), fits.of(*b)
    if fa is None or fb is None:
        return True
    rows = np.r_[np.arange(*a), np.arange(*b)]
    track = fits.track
    union = Track(track.tau[rows] - track.tau[rows[0]], track.u[rows], track.rows[rows])
    last_of_a = a[1] - a[0] - 1
    window = (float(union.tau[last_of_a]), float(union.tau[last_of_a + 1]))
    rules = fits.rules
    rss = switch_rss(union, fits.frame, fits.psi, (fa[0], fb[0]), window, rules.phi_max)
    if rss is None:
        return True
    dof = 2 * union.n - SPLIT_UNKNOWNS
    extra = SPLIT_UNKNOWNS - SWITCH_UNKNOWNS
    return f_ratio(rss, fa[1].rss + fb[1].rss, extra, dof, rules.floor) > rules.kink_f_min


def _joined(fits: _Fits, parts: Sequence[Interval], first: str, last: bool) -> list[Segment]:
    """The pieces with their joins; a contact (between pieces, before the first one when ``first``
    is CONTACT, after the last one when ``last``) sets CONTACT_MARGIN_ROWS rows aside on each of
    its sides, and a piece left with fewer than ``min_rows`` rows goes."""
    joins = [first, *(CONTACT if _is_contact(fits, a, b) else SWITCH for a, b in pairwise(parts))]
    out = []
    for i, ((lo, hi), join) in enumerate(zip(parts, joins, strict=True)):
        contact_after = last if i + 1 == len(joins) else joins[i + 1] == CONTACT
        lo += CONTACT_MARGIN_ROWS if join == CONTACT else 0
        hi -= CONTACT_MARGIN_ROWS if contact_after else 0
        if hi - lo >= fits.rules.min_rows:
            out.append(Segment(fits.track.part(lo, hi), join))
    return out


def segment(
    track: Track,
    frame: GravityFrame,
    psi: float,
    rules: PieceRules,
    first: str = START,
    last_contact: bool = False,
) -> list[Segment]:
    """The pieces of a flight track at the clip's psi: cut and stubbed where the F of the split
    exceeds ``kink_f_min``, every cut refined against its neighbours and classified as a switch or
    a contact; ``first`` is the join of the first piece and ``last_contact`` whether the flight
    ends at a contact. A track shorter than ``min_rows`` yields nothing."""
    if track.n < rules.min_rows:
        return []
    fits = _Fits(track, frame, psi, rules)
    return _joined(fits, _refined(fits, _cuts(fits, 0, track.n)), first, last_contact)


def line_rss(track: Track, iterations: int = 3) -> float:
    """Residual sum of squares of the track under constant velocity, P = p0 + v0 tau with p0_z = 1
    (the scale a projective line leaves free): the algebraic residual u_a (1 + v0_z tau) - p0_a -
    v0_a tau, linear in (p0_xy, v0), reweighted by 1 / P_z, with v0_z bounded so the depth stays
    above _DEPTH_FLOOR of the first row's."""
    tau, u, n = track.tau - track.tau[0], track.u, track.n
    design = np.zeros((2 * n, LINE_UNKNOWNS))
    for axis in (0, 1):
        rows = slice(axis * n, (axis + 1) * n)
        design[rows, axis] = -1.0
        design[rows, 2 + axis] = -tau
        design[rows, 4] = u[:, axis] * tau
    target = -u.T.ravel()
    lower, upper = np.full(LINE_UNKNOWNS, -np.inf), np.full(LINE_UNKNOWNS, np.inf)
    lower[4] = -(1.0 - _DEPTH_FLOOR) / float(tau[-1])
    weights, theta = np.ones(n), np.zeros(LINE_UNKNOWNS)
    for _ in range(iterations):
        w = np.tile(weights, 2)
        theta = lsq_linear(design * w[:, None], target * w, bounds=(lower, upper)).x
        weights = 1.0 / (1.0 + theta[4] * tau)
    line = (theta[None, :2] + theta[None, 2:4] * tau[:, None]) * weights[:, None]
    return float(np.sum((u - line) ** 2))
