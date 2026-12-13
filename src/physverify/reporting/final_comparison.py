"""The comparison table of the final run: B1 against the external judge on the fresh Kubric
set (Part 1), B1 at u_B1 on real and Kubric video (Part 2), and the verifier against the VLM on
VideoPhy-2 test (Part 3). Every number is computed here from the rows ``baselines compare`` and
``agreement compare`` wrote."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from physverify.baselines.records import PartRows
from physverify.baselines.rules import p1, part3
from physverify.baselines.settings import BootstrapSettings, Part, VlmComparisonSettings
from physverify.baselines.stats import (
    Estimate,
    Flag,
    Score,
    false_alarms,
    judge_flag,
    judge_score,
    paired_pairs,
    scene_detection,
    scene_pairs,
    unread_share,
)
from physverify.core.digests import file_sha256
from physverify.core.jsonio import read_model
from physverify.core.markdown import table
from physverify.reporting import final_agreement as agreement
from physverify.reporting.comparison_lines import (
    DESCRIPTIVE,
    Line,
    clip_rows,
    estimate_line,
    missing_line,
    rate_line,
)
from physverify.reporting.final_control import control_lines
from physverify.reporting.final_part2 import part2_lines
from physverify.reporting.final_rows import Row, ci_text, fmt
from physverify.stats.intervals import Rate

R2_PREFIX: Final = "R2.fpr"


@dataclass(frozen=True)
class ComparisonInputs:
    kubric: Path | None = None
    real: Path | None = None
    agreement_items: Path | None = None
    final_table: Path | None = None


class _FinalTable(BaseModel):
    """``final_table.json``, of which only its rows are read."""

    model_config = ConfigDict(frozen=True)
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class PairAccuracies:
    """Pair accuracy of B1, of the judge and their difference (``b1``, ``judge``, ``delta``) over
    a part's clean-perturbed pairs, and the share of its clips the judge left unread."""

    estimates: Mapping[str, Estimate]
    unread: float


def pair_accuracies(part: PartRows, boot: BootstrapSettings) -> PairAccuracies:
    """The computation behind both Part 1 of the table and the pair accuracy figure."""
    rows = clip_rows(part)
    return PairAccuracies(paired_pairs(scene_pairs(rows), boot), unread_share(rows))


def comparison_lines(inputs: ComparisonInputs, config: VlmComparisonSettings) -> list[Line]:
    kubric = _part(inputs.kubric, "kubric")
    real = _part(inputs.real, "real")
    return [
        *p1_lines(kubric, config, _src(inputs.kubric)),
        *control_lines(kubric, config.pairs, _src(inputs.kubric)),
        *part2_lines(kubric, real, config, _src(inputs.kubric), _src(inputs.real)),
        *judge_lines(kubric, real, config, _src(inputs.kubric), _src(inputs.real)),
        *r2_lines(inputs.final_table),
        *part3_lines(inputs.agreement_items, config),
    ]


def p1_lines(kubric: PartRows | None, config: VlmComparisonSettings, src: str) -> list[Line]:
    rule = "PA(B1) - PA(judge): CI low > 0 confirms"
    if kubric is None:
        return [missing_line("part1.delta", "pair accuracy, B1 minus judge (fresh Kubric)", rule)]
    pairs = pair_accuracies(kubric, config.pairs)
    found, unread = pairs.estimates, pairs.unread
    verdict = p1(found.get("delta"), unread, config.max_uninterpretable)
    note = f"judge unread {fmt(unread)} (limit {config.max_uninterpretable}); {_looks(kubric)}"
    return [
        estimate_line(
            "part1.pa_b1", "pair accuracy of B1 (fresh Kubric)", found["b1"], "", DESCRIPTIVE, src
        ),
        estimate_line(
            "part1.pa_judge",
            f"pair accuracy of {kubric.judge} (fresh Kubric)",
            found["judge"],
            "",
            DESCRIPTIVE,
            src,
        ),
        estimate_line(
            "part1.delta",
            "pair accuracy, B1 minus judge (fresh Kubric)",
            found["delta"],
            rule,
            verdict,
            src,
            note,
        ),
    ]


def judge_lines(
    kubric: PartRows | None,
    real: PartRows | None,
    config: VlmComparisonSettings,
    kubric_src: str,
    real_src: str,
) -> list[Line]:
    """The judge read the published way (score below its cut), described but judged by no rule."""
    lines: list[Line] = []
    if real is not None:
        flag = judge_flag(real.cut)
        for name, rate in _fprs(real, flag, judge_score, config).items():
            claim = f"FPR of {real.judge} < {fmt(real.cut)} on {name}"
            lines.append(rate_line(f"J.fpr.{name}", claim, rate, real_src))
    if kubric is not None:
        found = scene_detection(
            clip_rows(kubric), judge_flag(kubric.cut), judge_score, config.pairs
        )
        claim = f"TPR - FPR of {kubric.judge} < {fmt(kubric.cut)} (fresh Kubric)"
        lines.append(estimate_line("J.detection", claim, found, "", DESCRIPTIVE, kubric_src))
    return lines


def r2_lines(final_table: Path | None) -> list[Line]:
    """The final table's per-check real FPR rows, printed beside Part 2."""
    if final_table is None or not final_table.is_file():
        return [missing_line(R2_PREFIX, "final table: real video FPR per deciding check", "")]
    rows = read_model(_FinalTable, final_table).rows
    return [
        Line(
            row.id,
            f"final table: {row.criterion}",
            row.value,
            row.ci,
            row.threshold,
            DESCRIPTIVE,
            str(final_table),
            f"final table status {row.status}; {row.note}",
        )
        for row in rows
        if row.id.startswith(R2_PREFIX)
    ]


def part3_lines(items_path: Path | None, config: VlmComparisonSettings) -> list[Line]:
    rule = "BA(verifier) - BA(VLM): CI high < 0 confirms, CI low > 0 refutes, else no difference"
    claim = "balanced accuracy, verifier minus VLM (VideoPhy-2 test)"
    if items_path is None or not items_path.is_file():
        return [missing_line("part3.delta_ba", claim, rule)]
    items = agreement.partition(agreement.read_items(items_path), config.agreement_partition)
    boot = config.agreement
    found = agreement.paired(
        items,
        agreement.balanced_accuracy_difference,
        agreement.Bootstrap(boot.n, boot.seed, boot.ci),
    )
    share = agreement.decided_fraction(items, boot.ci)
    src = str(items_path)
    return [
        Line(
            "part3.delta_ba",
            claim,
            fmt(found.value),
            ci_text(found.low, found.high),
            rule,
            part3(found.low, found.high),
            src,
            f"n {found.n}; decided fraction {fmt(share.value)} {ci_text(share.low, share.high)}",
        )
    ]


def markdown(lines: Sequence[Line]) -> str:
    out = ["# Comparison table", ""]
    out += table(
        ("id", "claim", "value", "CI", "rule", "verdict", "source", "note"),
        ([x.id, x.claim, x.value, x.ci, x.rule, x.verdict, x.source, x.note] for x in lines),
    )
    return "\n".join(out) + "\n"


def as_json(lines: Sequence[Line], inputs: ComparisonInputs) -> str:
    paths = {k: v for k, v in asdict(inputs).items() if v is not None}
    shas = {k: file_sha256(Path(v)) for k, v in paths.items() if Path(v).is_file()}
    data = {"lines": [asdict(x) for x in lines], "inputs": {k: str(v) for k, v in paths.items()}}
    return json.dumps({**data, "input_sha256": shas}, indent=2, sort_keys=True) + "\n"


def _part(path: Path | None, part: Part) -> PartRows | None:
    if path is None or not path.is_file():
        return None
    found = read_model(PartRows, path)
    return found if found.part == part else None


def _fprs(
    part: PartRows, flag: Flag, score: Score, config: VlmComparisonSettings
) -> dict[str, Rate]:
    return {s.dataset: false_alarms(s.rows, flag, score, config.pairs.ci) for s in part.sets}


def _looks(part: PartRows) -> str:
    freeze = "development" if part.freeze is None else part.freeze[:12]
    return f"freeze {freeze}, looks {part.looks}"


def _src(path: Path | None) -> str:
    return "" if path is None else str(path)
