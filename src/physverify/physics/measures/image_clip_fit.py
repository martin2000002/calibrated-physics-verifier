"""R5a image_gravity: the joint fit of a clip's ballistic pieces under one gravity. The flights are
taken apart at the nominal psi and once more at the fitted one (image_pieces), the kept pieces are
fitted jointly (image_ballistics.joint_fit) and every piece whose tilt sits at the bound goes, the
rest refitted, until none does."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from physverify.physics.measures.image_ballistics import GravityFrame, JointFit, joint_fit
from physverify.physics.measures.image_pieces import Drop, FlightTrack, Piece, build_pieces
from physverify.physics.measures.image_tilts import PieceRules

PASSES = 2
"""Pieces are cut at the nominal psi, then once more at the fitted one."""
AT_BOUND = "bound"
"""Why a piece goes here: its tilt in the joint fit sits at the bound."""


@dataclass(frozen=True, eq=False)
class ClipFit:
    """The clip's kept pieces and their joint fit (None when it failed), the object index and the
    reason of each piece dropped (image_pieces' reasons or AT_BOUND), the rows the segmentation set
    aside and the floor the pieces were held to."""

    pieces: list[Piece]
    fit: JointFit | None
    dropped: tuple[Drop, ...]
    rows_aside: int
    floor: float

    def of_object(self, index: int) -> list[int]:
        return [k for k, p in enumerate(self.pieces) if p.index == index]

    def lost_a_piece(self, index: int) -> bool:
        return any(i == index for i, _ in self.dropped)


def fit_clip(
    flights: Sequence[FlightTrack],
    frame: GravityFrame,
    rules: PieceRules,
    psi_max: float,
    phi_max: float,
) -> ClipFit:
    """Build the pieces and fit them jointly over ``PASSES`` passes, then drop the pieces at the
    phi bound and refit; a clip whose joint fit fails keeps the pieces and no fit."""
    psi = 0.0
    fit: JointFit | None = None
    pieces: list[Piece] = []
    dropped: tuple[Drop, ...] = ()
    aside, floor = 0, rules.floor
    for _ in range(PASSES):
        built = build_pieces(flights, frame, psi, rules)
        pieces, dropped = built.pieces, built.dropped
        aside, floor = built.rows_aside, built.floor
        fit = _joint(pieces, frame, psi, psi_max, phi_max, rules.floor)
        if fit is None:
            return ClipFit(pieces, None, dropped, aside, floor)
        psi = fit.psi
    while fit is not None and bool(np.any(fit.phi_at_bound(phi_max))):
        bound = fit.phi_at_bound(phi_max)
        dropped += tuple((p.index, AT_BOUND) for p in itertools.compress(pieces, bound))
        pieces = list(itertools.compress(pieces, ~bound))
        fit = _joint(pieces, frame, fit.psi, psi_max, phi_max, rules.floor)
    return ClipFit(pieces, fit, dropped, aside, floor)


def _joint(
    pieces: Sequence[Piece],
    frame: GravityFrame,
    psi: float,
    psi_max: float,
    phi_max: float,
    floor: float,
) -> JointFit | None:
    tracks, phi0 = [p.track for p in pieces], [p.own.phi for p in pieces]
    return joint_fit(tracks, frame, psi, phi0, psi_max, phi_max, floor)
