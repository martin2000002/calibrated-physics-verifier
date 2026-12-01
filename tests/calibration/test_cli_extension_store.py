"""``calibrate dev-score`` and ``calibrate fit`` with an extension store
(``calibration.extension_stores``): the store's checks run on its own manifests, its clips and
scenes are fitted under ``<version>/<id>``, and an exclusive store alone fits its checks while
every other check comes out as without it."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from calib_cli_cases import ALL, BASE, EXTENSION, FAST, PlainDataset, use
from calibration_cases import CHECKS, DATASET, missing
from cli_runner import CliRunner
from store_cases import (
    STORE,
    STORE_NAME,
    STORE_SUBSET,
    STORED,
    EvalOnlyStore,
    ExtendedStoredDataset,
    Handed,
    PartlyCoveredDataset,
    SharedIdentityDataset,
    SourceRunner,
    StoredDataset,
    StoreSource,
    store_entry,
    store_flags,
)
from verify_runs import write_verify_run

from physverify.app import calibration as app_calibration
from physverify.app.sealing import Selection
from physverify.calibration.artifact import DatasetRef
from physverify.calibration.artifact_io import load_calibration
from physverify.calibration.extension_store import DISABLE
from physverify.calibration.oof import DEVSCORE_OOF_FILE
from physverify.calibration.settings import CalibrationSettings
from physverify.config.models import Settings
from physverify.core.markdown import SIG4
from physverify.finetune.scorers.graded import monotonicity_weight, stratum_weights
from physverify.freeze.errors import QueryError
from physverify.freeze.selection import require_whole_fit
from physverify.schema.checks import InputLevel
from physverify.schema.clip import ClipManifest
from physverify.verification.runner import VerificationReport

OTHERS = ("R1", "R3a")
ARTIFACT = CalibrationSettings.model_fields["artifact"].default
Calls = list[tuple[str | None, int]]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    found: Calls = []
    Handed.ids.clear()
    runner = SourceRunner(found)
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: runner)
    monkeypatch.setattr(app_calibration, "_input_source", lambda session, dataset, level: dataset)
    return found


def command(cli: CliRunner, leaf: Sequence[str], *extra: str) -> Any:
    """``calibrate <leaf>`` with the ``--set`` pairs of ``extra`` moved before the command."""
    sets = [a for i, a in enumerate(extra) if "--set" in extra[i - 1 : i + 1]]
    rest = [a for a in extra if a not in sets]
    return cli(*FAST, *sets, "calibrate", *leaf, "--dataset", DATASET, *rest)


def devscore_result(cli: CliRunner, *extra: str) -> Any:
    return command(cli, ("dev-score",), "--level", "oracle", *extra)


def devscore(cli: CliRunner, *extra: str) -> tuple[str, dict[str, Any]]:
    result = devscore_result(cli, *extra)
    assert result.code == 0, result.err
    run_dir = Path(result.out.split("run: ")[1].split()[0])
    return result.out, json.loads((run_dir / "devscore.json").read_text(encoding="utf-8"))


def oof_of(out: str) -> dict[str, Any]:
    run_dir = Path(out.split("run: ")[1].split()[0])
    found: dict[str, Any] = json.loads((run_dir / DEVSCORE_OOF_FILE).read_text(encoding="utf-8"))
    return found["levels"][0]


def no_stores() -> tuple[str, ...]:
    return ("--set", f"calibration.dataset={DATASET}")


def fitted_on(out: str) -> DatasetRef:
    path = Path(out.split("calibration: ")[1].split()[0])
    return load_calibration(path).artifact.dataset


def test_the_store_reuses_the_base_ids() -> None:
    """The precondition of every test here: without relabelling, the store would collide."""
    assert {c.clip_id for c in STORED.clips} & {c.clip_id for c in BASE.clips}
    assert {c.scene_id for c in STORED.clips} <= {c.scene_id for c in BASE.clips}


def test_an_exclusive_store_alone_fits_its_checks(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, StoredDataset)
    plain_out, plain = devscore(cli, *no_stores())
    out, stored = devscore(cli, *store_flags())
    n_base, n_store = len(BASE.clips), len(STORED.clips)
    assert calls == [(None, n_base), (None, n_base), (STORE, n_store)]
    assert "extension" not in plain_out
    assert f"extension {STORE_NAME}: {n_store} clips, 20 scenes, only for R5b (exclusive)" in out
    assert stored["dataset"]["subset"] == f"{plain['dataset']['subset']}+{STORE_NAME}"
    before, after = plain["levels"][0], stored["levels"][0]
    assert {c: before["checks"][c] for c in OTHERS} == {c: after["checks"][c] for c in OTHERS}
    assert before["checks"]["R5b"] != after["checks"]["R5b"]
    population = ("n_positive", "n_negative")
    assert [before["auroc_cv"][k] for k in population] == [after["auroc_cv"][k] for k in population]
    plain_oof, oof = oof_of(plain_out), oof_of(out)
    assert [c["clip_id"] for c in plain_oof["aggregate"]] == [
        c["clip_id"] for c in oof["aggregate"]
    ]
    assert {c["scene_id"].split("/")[0] for c in oof["checks"]["R5b"]} == {STORE}
    assert {c: plain_oof["checks"][c] for c in OTHERS} == {c: oof["checks"][c] for c in OTHERS}
    assert not [i for i in Handed.ids if "/" in i]


def _without(report: VerificationReport, check_id: str) -> VerificationReport:
    return replace(
        report,
        results=tuple(r for r in report.results if r.check_id != check_id),
        table=tuple(r for r in report.table if r.check_id != check_id),
    )


def test_exclusive_is_a_base_without_the_checks_rows(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5b of an exclusive store equals R5b of a non-exclusive store over a base without R5b."""
    use(monkeypatch, StoredDataset)
    _, exclusive = devscore(cli, *store_flags())
    runner = SourceRunner([], base=_without(ALL, "R5b"))
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: runner)
    _, shared = devscore(cli, *store_flags(store_entry(exclusive=False)))
    assert exclusive["levels"][0]["checks"]["R5b"] == shared["levels"][0]["checks"]["R5b"]


def test_the_fit_counts_every_clip_under_its_own_id(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use(monkeypatch, StoredDataset)
    out = tmp_path / "live.json"
    result = command(cli, ("fit",), "--level", "oracle", "--out", str(out), *store_flags())
    assert result.code == 0, result.err
    dataset = load_calibration(out).artifact.dataset
    n_scenes = len({c.scene_id for c in BASE.clips}) + len({c.scene_id for c in STORED.clips})
    assert (dataset.n_clips, dataset.n_scenes) == (len(BASE.clips) + len(STORED.clips), n_scenes)
    assert dataset.whole_population
    assert not [i for i in Handed.ids if "/" in i]


def test_an_exclusive_store_supersedes_a_subset_of_its_checks(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, StoredDataset)
    _, alone = devscore(cli, *store_flags())
    use(monkeypatch, ExtendedStoredDataset)
    out, superseding = devscore(cli, *store_flags())
    assert f"extension {EXTENSION}: superseded by {STORE} (R5b)" in out
    assert calls[2:] == [(None, len(BASE.clips)), (STORE, len(STORED.clips))]
    assert superseding["dataset"]["subset"] == alone["dataset"]["subset"]
    assert superseding["levels"] == alone["levels"]


def test_a_subset_partly_exclusive_is_refused(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, PartlyCoveredDataset)
    result = devscore_result(cli, *store_flags())
    assert result.code != 0 and calls == []
    assert f"subset {EXTENSION!r} counts for ['R1', 'R5b'], of which only ['R5b']" in result.err


def test_only_a_run_without_clips_reads_the_stores(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--clips is a rehearsal on the base: no store is run, and the fit is not whole."""
    use(monkeypatch, StoredDataset)
    whole = fitted_on(devscore(cli, *store_flags())[0])
    picked = [arg for c in BASE.clips for arg in ("--clips", c.clip_id)]
    out, report = devscore(cli, *store_flags(), *picked)
    chosen = fitted_on(out)
    assert calls[2:] == [(None, len(BASE.clips))] and "extension" not in out
    assert "+" not in report["dataset"]["subset"]
    assert whole.whole_population and not chosen.whole_population
    assert chosen.population_hash == whole.population_hash == whole.clip_ids_hash


def test_the_freeze_adopts_a_store_fit_and_refuses_a_rehearsal(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The iteration's step 5 with an exclusive store fits the whole population, which
    require_whole_fit accepts; the same with --clips is a rehearsal it refuses."""
    use(monkeypatch, StoredDataset)
    picked = [arg for c in BASE.clips for arg in ("--clips", c.clip_id)]
    for name, extra in (("it7-store", ()), ("it7-rehearsal", tuple(picked))):
        out, _ = devscore(cli, *store_flags(), *extra)
        iteration = tmp_path / name
        iteration.mkdir()
        shutil.copy(Path(out.split("calibration: ")[1].split()[0]), iteration / ARTIFACT)
    require_whole_fit(tmp_path / "it7-store", "it7-store")
    with pytest.raises(QueryError, match="a rehearsal is not an iteration"):
        require_whole_fit(tmp_path / "it7-rehearsal", "it7-rehearsal")


def test_the_sealed_guard_sees_each_store(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Sequence[Selection]] = []

    def record(context: object, command: str, selections: Sequence[Selection], **_: object) -> None:
        seen.append(selections)

    monkeypatch.setattr(app_calibration, "guard_sealed", record)
    use(monkeypatch, StoredDataset)
    devscore(cli, *store_flags())
    (base, store), *_ = seen
    assert (store.dataset, store.subset, store.clips) == (DATASET, STORE_SUBSET, STORED.clips)
    assert base.clips == BASE.clips


def test_a_fit_from_a_run_refuses_the_stores(
    cli: CliRunner,
    calls: Calls,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    use(monkeypatch, StoredDataset)
    write_verify_run(settings, "base", BASE)
    out = str(tmp_path / "c.json")
    result = command(cli, ("fit",), "--from-run", "base", "--out", out, *store_flags())
    assert result.code != 0
    assert f"does not read extension stores ({STORE})" in result.err and DISABLE in result.err


class _EvalOnly(StoredDataset):
    store = EvalOnlyStore


class _SharedStores(StoredDataset):
    store = SharedIdentityDataset.store


@pytest.mark.parametrize(
    ("dataset", "entries", "error"),
    [
        (_EvalOnly, (), f"extension store {STORE}: subset {STORE_SUBSET!r} has no split=calib"),
        (StoredDataset, (store_entry(subset="gone"),), f"extension store {STORE}: subset 'gone'"),
        (StoredDataset, (store_entry(checks='"R9"'),), "checks_only names inactive checks"),
        (PlainDataset, (), f"{DATASET} cannot read another dataset version"),
        (SharedIdentityDataset, (), f"has the cache identity of the base {DATASET}"),
        (
            _SharedStores,
            (store_entry("v-a"), store_entry("v-b")),
            "extension store v-b has the cache identity of extension store v-a",
        ),
    ],
)
def test_a_store_it_cannot_read_stops_before_any_check(
    cli: CliRunner,
    calls: Calls,
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str],
    dataset: type[PlainDataset],
    entries: tuple[str, ...],
    error: str,
) -> None:
    use(monkeypatch, dataset)
    result = devscore_result(cli, *store_flags(*entries))
    assert result.code != 0 and calls == []
    assert error in result.err and DISABLE in result.err
    assert not (Path(environ["HOME"]) / "sealed-ledger.txt").exists()


class _UncachedStoreRunner(SourceRunner):
    """A store clip whose heavy stage is not cached: every check abstains MISSING_INPUT."""

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        found = super().run(source, clips)
        if not isinstance(source, StoreSource):
            return found
        absent = tuple(
            replace(
                missing(u.check_id, c.clip_id, InputLevel.ORACLE), details={"error": "uncached"}
            )
            for c in clips
            for u in CHECKS
        )
        return replace(found, results=absent, table=())


def test_a_store_missing_from_the_cache_names_its_extraction(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, StoredDataset)
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: _UncachedStoreRunner([]))
    monkeypatch.setattr(app_calibration, "_input_source", lambda session, dataset, level: dataset)
    result = devscore_result(cli, *store_flags())
    assert result.code != 0
    assert f"extension {STORE_NAME}: {len(STORED.clips)} of {len(STORED.clips)} clips" in result.err
    command = (
        f"--set dataset.version={STORE} extract run --dataset {DATASET} --subset {STORE_SUBSET}"
    )
    assert command in result.err and DISABLE in result.err


def test_the_log_reads_rule_1_1_and_b1_under_each_stratum(
    cli: CliRunner, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a store changes in rule 1.1 and in B1's weights shows in the dev-score log."""
    use(monkeypatch, StoredDataset)
    out, _ = devscore(cli, *store_flags())
    stratum = load_calibration(Path(out.split("calibration: ")[1].split()[0])).stratum(
        InputLevel.ORACLE, "fast"
    )
    r5b = stratum.check("R5b")
    assert r5b is not None
    low = r5b.monotonicity.ci.low
    b1 = stratum_weights(stratum, monotonicity_weight)["R5b"]
    assert "oracle/fast: rule 1.1 keeps 2/9 (R1,R5b); B1 top R1 (monotonicity weight" in out
    assert (
        f"  R5b rule 1.1 kept; weight {SIG4(stratum.weight('R5b'))}; tau_b low {SIG4(low)}; "
        f"B1 weight {SIG4(b1)} (monotonicity weight {SIG4(low)})"
    ) in out
    assert (
        "  R2 rule 1.1 excluded (weight_not_positive); weight 0; tau_b low -; "
        "B1 weight 0 (no tau) (monotonicity weight 0)"
    ) in out
    assert 0.0 < b1 < 1.0
