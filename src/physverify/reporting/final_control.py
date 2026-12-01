"""The first run's configuration beside the configured one on the fresh Kubric rows:
the pair accuracy of B1 (v3) against the judge, and the AUROC of B1 and of B1 (v3) with their
paired difference. Every line is descriptive: the table never chooses between the two readings.
Without a ``v3`` cut in the rows there are no lines."""

from __future__ import annotations

from typing import Final

from physverify.baselines.records import PartRows
from physverify.baselines.settings import BootstrapSettings
from physverify.baselines.stats import (
    DELTA,
    b1_score,
    b1_v3_score,
    paired_auroc,
    paired_pairs,
    scene_pairs,
)
from physverify.reporting.comparison_lines import DESCRIPTIVE, Line, clip_rows, estimate_line

V3: Final = ".v3"
"""The id suffix of a line of the first run's configuration."""
B1_V3: Final = "B1 (v3)"


def control_lines(kubric: PartRows | None, boot: BootstrapSettings, src: str) -> list[Line]:
    if kubric is None or kubric.cuts.v3 is None:
        return []
    rows = clip_rows(kubric)
    pairs = paired_pairs(scene_pairs(rows), boot, b1_v3_score)
    aurocs = paired_auroc(rows, {"b1": b1_score, "b1_v3": b1_v3_score}, boot)
    auroc = "AUROC of {}, perturbed against clean clips (fresh Kubric)"
    lines = (
        ("part1.pa_b1" + V3, f"pair accuracy of {B1_V3} (fresh Kubric)", pairs["b1"]),
        (
            "part1.delta" + V3,
            f"pair accuracy, {B1_V3} minus {kubric.judge} (fresh Kubric)",
            pairs[DELTA],
        ),
        ("control.auroc_b1", auroc.format("B1"), aurocs["b1"]),
        ("control.auroc_b1" + V3, auroc.format(B1_V3), aurocs["b1_v3"]),
        (
            "control.auroc_b1.delta",
            f"AUROC of B1 minus AUROC of {B1_V3}, paired (fresh Kubric)",
            aurocs[DELTA],
        ),
    )
    return [estimate_line(id_, claim, found, "", DESCRIPTIVE, src) for id_, claim, found in lines]
