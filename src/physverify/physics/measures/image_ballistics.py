"""R5a image_gravity: the projective ballistic model of an image track under a shared gravity
direction, its joint least-squares fit over the pieces of a clip and the tilt contrast between
two pieces [accel_rel_diff].

A free flight seen by a still pinhole camera: P(tau) = p0 + v0 tau + (g / 2) d tau^2 with
|g| = STANDARD_GRAVITY, d a unit vector and u = P_xy / P_z the normalized image point. The object's
depth never enters: p0 and v0 are free per piece, so the image track alone constrains d, with g
fixing the metric scale (a change of |g| alone rescales the trajectory and leaves the track as it
is: this model reads directions only). In the gravity frame of the clip (d0 the camera gravity
direction, e1 the image x axis made orthogonal to d0, e2 = d0 x e1),
d(phi, psi) = cos psi (cos phi d0 + sin phi e1) + sin psi e2: phi, one per piece, tilts d toward
the image x axis, which a track measures well; psi, shared by every piece of the clip, is the
tilt within the image column that a single track barely constrains. Two pieces under one gravity
share phi, and 2 sin(|phi_a - phi_b| / 2), the chord between their directions, is v1's
accel_rel_diff for two accelerations of equal norm.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from physverify.schema.constants import STANDARD_GRAVITY

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Vec = NDArray[np.float64]

PIECE_UNKNOWNS = 7
"""phi, p0 and v0 of one piece; psi is the clip's."""
MIN_ROWS = 4
"""Rows that leave a piece's own fit a residual: 2 n > PIECE_UNKNOWNS."""
LINEAR_UNKNOWNS = 6
EX = np.array([1.0, 0.0, 0.0])
EY = np.array([0.0, 1.0, 0.0])
_BOUND_MARGIN = 1e-3


def unit(values: ArrayLike) -> Vec:
    v = np.asarray(values, dtype=np.float64)
    return np.asarray(v / np.linalg.norm(v), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class GravityFrame:
    """Orthonormal frame of the camera gravity direction ``d0``: ``e1`` the image x axis made
    orthogonal to it (the y axis when gravity runs along x), ``e2`` = d0 x e1."""

    d0: Vec
    e1: Vec
    e2: Vec

    @classmethod
    def of(cls, gravity_dir: ArrayLike) -> GravityFrame:
        d0 = unit(gravity_dir)
        axis = EX if abs(float(EX @ d0)) < 0.9 else EY
        e1 = unit(axis - float(axis @ d0) * d0)
        return cls(d0, e1, np.cross(d0, e1))

    def direction(self, phi: float, psi: float) -> Vec:
        in_plane = math.cos(phi) * self.d0 + math.sin(phi) * self.e1
        return np.asarray(math.cos(psi) * in_plane + math.sin(psi) * self.e2, dtype=np.float64)

    def directions(self, phis: FloatArray, psi: float) -> FloatArray:
        """(3, m) directions at the tilts ``phis`` and ``psi``."""
        in_plane = np.cos(phis)[None] * self.d0[:, None] + np.sin(phis)[None] * self.e1[:, None]
        return np.asarray(math.cos(psi) * in_plane + math.sin(psi) * self.e2[:, None])

    def d_phi(self, phi: float, psi: float) -> Vec:
        return np.asarray(
            math.cos(psi) * (-math.sin(phi) * self.d0 + math.cos(phi) * self.e1), dtype=np.float64
        )

    def d_psi(self, phi: float, psi: float) -> Vec:
        in_plane = math.cos(phi) * self.d0 + math.sin(phi) * self.e1
        return np.asarray(-math.sin(psi) * in_plane + math.cos(psi) * self.e2, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Track:
    """The normalized image track of one ballistic piece: ``tau`` seconds from its first row,
    ``u`` (n, 2) and the table ``rows`` it covers."""

    tau: FloatArray
    u: FloatArray
    rows: IntArray

    @property
    def n(self) -> int:
        return int(self.tau.size)

    def part(self, lo: int, hi: int) -> Track:
        tau = self.tau[lo:hi]
        return Track(tau - tau[0], self.u[lo:hi], self.rows[lo:hi])


@dataclass(frozen=True, eq=False)
class LinearFit:
    """(p0, v0) of a track under a known direction and the geometric residuals u - P_xy / P_z."""

    p0: Vec
    v0: Vec
    rss: float
    residuals: FloatArray
    points: FloatArray


def quadratic_offset(tau: FloatArray, d: Vec) -> FloatArray:
    """(n, 3) displacement (g / 2) d tau^2 of a free flight along ``d``."""
    return np.asarray(0.5 * STANDARD_GRAVITY * tau[:, None] ** 2 * d[None], dtype=np.float64)


def offset_points(tau: FloatArray, p0: Vec, v0: Vec, offset: FloatArray) -> FloatArray:
    return np.asarray(p0[None] + v0[None] * tau[:, None] + offset, dtype=np.float64)


def ballistic_points(tau: FloatArray, p0: Vec, v0: Vec, d: Vec) -> FloatArray:
    return offset_points(tau, p0, v0, quadratic_offset(tau, d))


def project(points: FloatArray) -> FloatArray:
    return np.asarray(points[:, :2] / points[:, 2:3], dtype=np.float64)


def linear_fit(track: Track, d: Vec, iterations: int = 3) -> LinearFit | None:
    """The free flight along ``d`` through the track (see ``offset_fit``)."""
    return offset_fit(track, quadratic_offset(track.tau, d), iterations)


def offset_fit(track: Track, offset: FloatArray, iterations: int = 3) -> LinearFit | None:
    """Least squares of the algebraic residual u_a P_z - P_a of P = p0 + v0 tau + offset, linear
    in (p0, v0), reweighted by 1 / P_z so it approaches the geometric residual; None when a
    solution puts a row behind the camera."""
    tau, u, n = track.tau, track.u, track.n
    target = np.concatenate([offset[:, axis] - u[:, axis] * offset[:, 2] for axis in (0, 1)])
    weights = np.ones(n)
    theta, points = np.zeros(LINEAR_UNKNOWNS), np.zeros((n, 3))
    for _ in range(iterations):
        design = _design(track, weights)
        theta = np.linalg.lstsq(design, target * np.tile(weights, 2), rcond=None)[0]
        points = offset_points(tau, theta[:3], theta[3:], offset)
        depth = points[:, 2]
        if not (bool(np.all(np.isfinite(depth))) and bool(np.all(depth > 0.0))):
            return None
        weights = 1.0 / depth
    residuals = u - project(points)
    return LinearFit(theta[:3], theta[3:], float(np.sum(residuals**2)), residuals, points)


def _design(track: Track, weights: FloatArray) -> FloatArray:
    """The (2 n, LINEAR_UNKNOWNS) design of the algebraic residual, rows weighted."""
    tau, u, n = track.tau, track.u, track.n
    design = np.zeros((2 * n, LINEAR_UNKNOWNS))
    for axis in (0, 1):
        rows = slice(axis * n, (axis + 1) * n)
        design[rows, axis] = -1.0
        design[rows, 3 + axis] = -tau
        design[rows, 2] = u[:, axis]
        design[rows, 5] = u[:, axis] * tau
        design[rows] *= weights[:, None]
    return design


def tilt_costs(
    track: Track, frame: GravityFrame, psi: float, phis: FloatArray, iterations: int = 2
) -> FloatArray:
    """The geometric residual sum of squares of the track alone at each tilt of ``phis``: (p0, v0)
    solved per tilt by the algebraic least squares, every tilt sharing one set of row weights
    (ones, then the reciprocal depths of the best tilt's solution). inf where a solution puts a
    row behind the camera."""
    tau, u, n = track.tau, track.u, track.n
    q = 0.5 * STANDARD_GRAVITY * tau**2
    d = frame.directions(phis, psi)
    targets = np.zeros((2 * n, phis.size))
    for axis in (0, 1):
        rows = slice(axis * n, (axis + 1) * n)
        targets[rows] = q[:, None] * (d[axis][None] - u[:, axis, None] * d[2][None])
    weights = np.ones(n)
    costs = np.full(phis.size, math.inf)
    for _ in range(iterations):
        weighted = targets * np.tile(weights, 2)[:, None]
        thetas = np.linalg.lstsq(_design(track, weights), weighted, rcond=None)[0]
        t = tau[:, None, None]
        points = thetas[None, :3] + thetas[None, 3:] * t + q[:, None, None] * d[None]
        depth = points[:, 2]
        front = np.all(np.isfinite(depth) & (depth > 0.0), axis=0)
        if not bool(np.any(front)):
            return costs
        safe = np.where(depth > 0.0, depth, 1.0)
        residuals = u[:, :, None] - points[:, :2] / safe[:, None]
        costs = np.where(front, np.sum(residuals**2, axis=(0, 1)), math.inf)
        weights = 1.0 / depth[:, int(np.argmin(costs))]
    return np.asarray(costs, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class JointFit:
    """psi and the per-piece phi (radians) of the clip with their covariance, under one residual
    scale ``sigma_u`` (normalized image units) pooled over every piece."""

    psi: float
    phi: FloatArray
    cov: FloatArray
    sigma_u: float
    rss: float
    dof: int

    def at_bound(self, psi_max: float) -> bool:
        return abs(self.psi) >= psi_max - _BOUND_MARGIN

    def phi_at_bound(self, phi_max: float) -> NDArray[np.bool_]:
        return np.asarray(np.abs(self.phi) >= phi_max - _BOUND_MARGIN)


@dataclass(frozen=True, eq=False)
class _Layout:
    """Columns of the joint unknowns x = [psi, phi_1..phi_m, p0_1, v0_1, ..., p0_m, v0_m]."""

    pieces: int

    @property
    def size(self) -> int:
        return 1 + PIECE_UNKNOWNS * self.pieces

    def phi(self, i: int) -> int:
        return 1 + i

    def p0(self, i: int) -> slice:
        start = 1 + self.pieces + LINEAR_UNKNOWNS * i
        return slice(start, start + 3)

    def v0(self, i: int) -> slice:
        start = 1 + self.pieces + LINEAR_UNKNOWNS * i + 3
        return slice(start, start + 3)


def _initial(
    tracks: Sequence[Track], frame: GravityFrame, psi0: float, phi0: Sequence[float]
) -> FloatArray | None:
    layout = _Layout(len(tracks))
    x = np.zeros(layout.size)
    x[0] = psi0
    for i, (track, phi) in enumerate(zip(tracks, phi0, strict=True)):
        fit = linear_fit(track, frame.direction(phi, psi0))
        if fit is None:
            return None
        x[layout.phi(i)] = phi
        x[layout.p0(i)] = fit.p0
        x[layout.v0(i)] = fit.v0
    return x


def _residuals(x: FloatArray, tracks: Sequence[Track], frame: GravityFrame) -> FloatArray:
    layout = _Layout(len(tracks))
    out = []
    for i, track in enumerate(tracks):
        d = frame.direction(float(x[layout.phi(i)]), float(x[0]))
        points = ballistic_points(track.tau, x[layout.p0(i)], x[layout.v0(i)], d)
        out.append((track.u - project(points)).ravel())
    return np.concatenate(out)


def _jacobian(x: FloatArray, tracks: Sequence[Track], frame: GravityFrame) -> FloatArray:
    layout = _Layout(len(tracks))
    total = 2 * sum(t.n for t in tracks)
    jac = np.zeros((total, layout.size))
    psi, start = float(x[0]), 0
    for i, track in enumerate(tracks):
        phi = float(x[layout.phi(i)])
        points = ballistic_points(
            track.tau, x[layout.p0(i)], x[layout.v0(i)], frame.direction(phi, psi)
        )
        n, z = track.n, points[:, 2]
        # d(u_hat) / d(P) per row, (n, 2, 3): the residual is u - u_hat, hence the minus signs.
        du = np.zeros((n, 2, 3))
        du[:, 0, 0] = du[:, 1, 1] = 1.0 / z
        du[:, :, 2] = -points[:, :2] / z[:, None] ** 2
        q = 0.5 * STANDARD_GRAVITY * track.tau**2
        rows = slice(start, start + 2 * n)
        jac[rows, 0] = -(du @ (q[:, None] * frame.d_psi(phi, psi)[None])[..., None])[..., 0].ravel()
        jac[rows, layout.phi(i)] = -(du @ (q[:, None] * frame.d_phi(phi, psi)[None])[..., None])[
            ..., 0
        ].ravel()
        jac[rows, layout.p0(i)] = -du.reshape(2 * n, 3)
        jac[rows, layout.v0(i)] = -(du * track.tau[:, None, None]).reshape(2 * n, 3)
        start += 2 * n
    return jac


def joint_fit(
    tracks: Sequence[Track],
    frame: GravityFrame,
    psi0: float,
    phi0: Sequence[float],
    psi_max: float,
    phi_max: float,
    floor: float,
) -> JointFit | None:
    """Geometric least squares over every piece, |psi| <= psi_max and |phi_i| <= phi_max, from
    the pieces' own tilts ``phi0`` at ``psi0``. ``sigma_u^2`` is the residual mean square floored
    at ``floor^2`` (the pixel floor in normalized units); the covariance of (psi, phi) is
    sigma_u^2 (J^T J)^-1 at the solution. None when a piece cannot be initialised in front of the
    camera, the unknowns outnumber the equations or the normal matrix is singular."""
    layout = _Layout(len(tracks))
    dof = 2 * sum(t.n for t in tracks) - layout.size
    if not tracks or dof <= 0:
        return None
    margin = _BOUND_MARGIN
    phi_start = [float(np.clip(p, -phi_max + margin, phi_max - margin)) for p in phi0]
    x0 = _initial(
        tracks, frame, float(np.clip(psi0, -psi_max + margin, psi_max - margin)), phi_start
    )
    if x0 is None:
        return None
    lower, upper = np.full(layout.size, -np.inf), np.full(layout.size, np.inf)
    lower[0], upper[0] = -psi_max, psi_max
    lower[1 : 1 + layout.pieces], upper[1 : 1 + layout.pieces] = -phi_max, phi_max
    result = least_squares(
        _residuals,
        x0,
        jac=_jacobian,
        bounds=(lower, upper),
        method="trf",
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=400,
        args=(tracks, frame),
    )
    x = np.asarray(result.x, dtype=np.float64)
    residuals = _residuals(x, tracks, frame)
    if not bool(np.all(np.isfinite(residuals))):
        return None
    rss = float(residuals @ residuals)
    sigma_u = max(math.sqrt(rss / dof), floor)
    jac = _jacobian(x, tracks, frame)
    try:
        inverse = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        return None
    angles = slice(0, 1 + layout.pieces)
    cov = sigma_u**2 * inverse[angles, angles]
    if not (bool(np.all(np.isfinite(cov))) and bool(np.all(np.diag(cov) >= 0.0))):
        return None
    return JointFit(float(x[0]), x[1 : 1 + layout.pieces].copy(), cov, sigma_u, rss, dof)


@dataclass(frozen=True)
class Contrast:
    """phi_a - phi_b of two pieces of one joint fit, in radians, with its propagated sigma."""

    dphi: float
    sigma: float

    @property
    def z(self) -> float:
        return self.dphi / self.sigma if self.sigma > 0.0 else math.copysign(math.inf, self.dphi)

    @property
    def magnitude(self) -> float:
        """Chord between the two directions: v1's accel_rel_diff at equal |g|."""
        return 2.0 * math.sin(abs(self.dphi) / 2.0)

    @property
    def magnitude_sigma(self) -> float:
        return math.cos(abs(self.dphi) / 2.0) * self.sigma


def contrast(fit: JointFit, a: int, b: int) -> Contrast:
    ia, ib = 1 + a, 1 + b
    var = fit.cov[ia, ia] + fit.cov[ib, ib] - 2.0 * fit.cov[ia, ib]
    return Contrast(float(fit.phi[a] - fit.phi[b]), math.sqrt(max(float(var), 0.0)))
