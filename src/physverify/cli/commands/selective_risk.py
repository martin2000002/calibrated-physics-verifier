"""``physverify selective-risk``: risk-coverage of the threshold policy and the choice of k*.

It is not heavy, since the cases come from cached chains (``selective_risk.tables``)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from physverify.app.selective_risk import abstention_curve, fit_abstention
from physverify.cli import options as opt
from physverify.cli.context import app_context, echo_err

NAME = "selective-risk"

app = typer.Typer(help="Risk-coverage of the verdict policy and the abstention level k*.")

OracleTableOption = Annotated[
    Path | None,
    typer.Option(
        help=(
            "Oracle-level table for the reference (default: the calibration chain's oracle"
            " stratum)."
        )
    ),
]
PerceivedTableOption = Annotated[
    Path | None,
    typer.Option(
        help=(
            "Perceived-level table for the decisions (default: the calibration chain's"
            " perceived stratum)."
        )
    ),
]
ProvisionalOption = Annotated[
    bool,
    typer.Option(
        help="Ignore the calibration artifact: both levels use verify's fallback table "
        "(paths.thresholds, else the provisional taus)."
    ),
]


@app.command("fit", help="Choose k* on the calibration split; writes abstention.json.")
def fit(
    ctx: typer.Context,
    oracle_table: OracleTableOption = None,
    perceived_table: PerceivedTableOption = None,
    provisional: ProvisionalOption = False,
) -> None:
    lines = fit_abstention(
        app_context(ctx), f"{NAME} fit", oracle_table, perceived_table, provisional, err=echo_err
    )
    for line in lines:
        typer.echo(line)


@app.command("curve", help="Held-out curve, raw vs calibrated table, per check, real video.")
def curve(
    ctx: typer.Context,
    dataset: opt.DatasetOption = None,
    subset: opt.SubsetOption = None,
    real_dataset: opt.RealDatasetOption = None,
    oracle_table: OracleTableOption = None,
    perceived_table: PerceivedTableOption = None,
    provisional: ProvisionalOption = False,
) -> None:
    lines = abstention_curve(
        app_context(ctx),
        f"{NAME} curve",
        oracle_table,
        perceived_table,
        provisional,
        dataset=dataset,
        subset=subset,
        real_datasets=real_dataset,
        err=echo_err,
    )
    for line in lines:
        typer.echo(line)
