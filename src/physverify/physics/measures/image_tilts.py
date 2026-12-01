"""R5a image_gravity: the own fit of one piece at the clip's shared tilt psi (its tilt phi toward
the image x axis and its residual), the rules every piece of a clip is held to and the F ratio
every test against the piece model is read with."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from physverify.physics.measures.image_ballistics import (
    MIN_ROWS,
    PIECE_UNKNOWNS,
    GravityFrame,
    LinearFit,
    Track,
    linear_fit,
    tilt_costs,
)

_FINE_STEPS = 25

Tilt = tuple[float, LinearFit]


@dataclass(frozen=True)
class PieceRules:
    """Segmentation and cleaning rules: ``min_rows`` per piece (at least MIN_ROWS), ``kink_f_min``
    the F every test against the piece model must exceed (a cut, a stub, a contact, the gravity
    gate), ``bad_piece_sigmas`` the own residual (over the clip's floor) that drops a piece,
    ``floor`` the pixel floor in normalized image units, ``phi_max`` and ``phi_step`` (radians) of
    the own tilt grid."""

    min_rows: int
    kink_f_min: float
    bad_piece_sigmas: float
    floor: float
    phi_max: float
    phi_step: float

    def __post_init__(self) -> None:
        if self.min_rows < MIN_ROWS:
            raise ValueError(f"min_rows {self.min_rows} < {MIN_ROWS}: a piece needs a residual")


@dataclass(frozen=True, eq=False)
class OwnFit:
    """A piece fitted alone at the clip's psi: its tilt ``phi`` and residual ``sigma`` with
    PIECE_UNKNOWNS unknowns."""

    phi: float
    sigma: float
    fit: LinearFit


def f_ratio(rss_null: float, rss_alt: float, extra: int, dof: int, floor: float) -> float:
    """F of a model with ``extra`` more unknowns against the one it extends: the residual drop per
    extra unknown over the larger model's residual mean square (``dof`` degrees of freedom),
    floored at ``floor^2``."""
    scale = max(rss_alt, dof * floor**2) / dof
    return ((rss_null - rss_alt) / extra) / scale


def best_tilt(track: Track, frame: GravityFrame, psi: float, rules: PieceRules) -> Tilt | None:
    """The tilt within +-phi_max with the smallest residual of the track alone at ``psi``: the grid
    of ``phi_step``, a grid _FINE_STEPS times finer around its minimum and the vertex of the
    parabola through the three finest points. None when no tilt keeps every row in front of the
    camera."""
    if track.n < MIN_ROWS:
        return None
    coarse = np.arange(-rules.phi_max, rules.phi_max + rules.phi_step / 2, rules.phi_step)
    cost = tilt_costs(track, frame, psi, np.asarray(coarse, dtype=np.float64))
    if not bool(np.any(np.isfinite(cost))):
        return None
    centre, step = float(coarse[int(np.argmin(cost))]), rules.phi_step / _FINE_STEPS
    around = centre + np.arange(-_FINE_STEPS, _FINE_STEPS + 1) * step
    fine = np.asarray(around[np.abs(around) <= rules.phi_max], dtype=np.float64)
    cost = tilt_costs(track, frame, psi, fine)
    j = int(np.argmin(cost))
    phi = float(fine[j])
    if 0 < j < fine.size - 1 and bool(np.all(np.isfinite(cost[j - 1 : j + 2]))):
        curvature = cost[j - 1] - 2.0 * cost[j] + cost[j + 1]
        if curvature > 0.0:
            phi += 0.5 * step * float((cost[j - 1] - cost[j + 1]) / curvature)
    for candidate in (phi, float(fine[j])):
        fit = linear_fit(track, frame.direction(candidate, psi))
        if fit is not None:
            return candidate, fit
    return None


def own_fit(track: Track, frame: GravityFrame, psi: float, rules: PieceRules) -> OwnFit | None:
    """The piece's tilt at ``psi`` and its residual sigma with PIECE_UNKNOWNS unknowns; None when
    no tilt keeps the track in front of the camera."""
    tilt = best_tilt(track, frame, psi, rules)
    if tilt is None:
        return None
    phi, fit = tilt
    return OwnFit(phi, math.sqrt(fit.rss / (2 * track.n - PIECE_UNKNOWNS)), fit)
