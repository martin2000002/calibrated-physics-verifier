"""``calibrate dev-score`` and ``calibrate fit`` over a dataset that declares a calibration
extension (a ``checks_only`` subset): its clips join the calib run, its scenes count for R5b only,
and the other checks come out as without it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from calib_cli_cases import (
    ALL,
    BASE,
    EXTENSION,
    EXTRA,
    FAST,
    ExtendedDataset,
    PlainDataset,
    SubsetRunner,
    only,
    use,
)
from calibration_cases import CHECKS, DATASET, missing
from cli_runner import CliRunner
from verify_runs import write_verify_run

from physverify.app import calibration as app_calibration
from physverify.calibration.artifact import DatasetRef
from physverify.calibration.artifact_io import load_calibration
from physverify.config.models import Settings
from physverify.schema.checks import InputLevel
from physverify.schema.clip import ClipManifest
from physverify.verification.runner import VerificationReport

OTHERS = ("R1", "R3a")


class _UncachedRunner(SubsetRunner):
    """The extension's clips come back as the verify runner returns a clip whose heavy stage is
    not in the cache: every check abstains MISSING_INPUT and the run goes on."""

    def run(self, source: object, clips: Sequence[ClipManifest]) -> VerificationReport:
        found = super().run(source, clips)
        lost = {c.clip_id for c in EXTRA.clips}
        kept = only(found, {c.clip_id for c in clips} - lost)
        absent = tuple(
            replace(missing(u.check_id, c.clip_id, InputLevel.ORACLE), details={"error": UNCACHED})
            for c in clips
            if c.clip_id in lost
            for u in CHECKS
        )
        return replace(kept, results=kept.results + absent, clips=found.clips)


UNCACHED = "a heavy stage is not cached; run `physverify extract run --dataset x` first"


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    found: list[int] = []
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: SubsetRunner(found))
    monkeypatch.setattr(app_calibration, "_input_source", lambda session, dataset, level: None)
    return found


def devscore(cli: CliRunner, *extra: str) -> tuple[str, dict[str, Any]]:
    result = cli(*FAST, "calibrate", "dev-score", "--dataset", DATASET, "--level", "oracle", *extra)
    assert result.code == 0, result.err
    run_dir = Path(result.out.split("run: ")[1].split()[0])
    return result.out, json.loads((run_dir / "devscore.json").read_text(encoding="utf-8"))


def test_devscore_adds_the_extension_for_its_checks_only(
    cli: CliRunner, calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, PlainDataset)
    plain_out, plain = devscore(cli)
    use(monkeypatch, ExtendedDataset)
    out, extended = devscore(cli)
    assert calls == [len(BASE.clips), len(ALL.clips)]
    assert "extension" not in plain_out
    assert f"extension {EXTENSION}: {len(EXTRA.clips)} clips, 20 scenes, only for R5b" in out
    assert extended["dataset"]["subset"] == f"{plain['dataset']['subset']}+{EXTENSION}"
    before, after = plain["levels"][0]["checks"], extended["levels"][0]["checks"]
    assert {c: before[c] for c in OTHERS} == {c: after[c] for c in OTHERS}
    assert before["R5b"] != after["R5b"]


def test_explicit_clips_take_no_extension(
    cli: CliRunner, calls: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, ExtendedDataset)
    picked = [arg for c in BASE.clips for arg in ("--clips", c.clip_id)]
    out, report = devscore(cli, *picked)
    assert calls == [len(BASE.clips)] and "extension" not in out
    assert "+" not in report["dataset"]["subset"]


def fit_from(cli: CliRunner, settings: Settings, report: VerificationReport, out: Path) -> Any:
    write_verify_run(settings, out.stem, report)
    result = cli(*FAST, "calibrate", "fit", "--dataset", DATASET, "--from-run", out.stem,
                 "--out", str(out))  # fmt: skip
    assert result.code == 0, result.err
    return json.loads(out.read_text(encoding="utf-8"))


def test_a_fit_from_a_run_scopes_the_extension_clips_it_holds(
    cli: CliRunner, settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use(monkeypatch, ExtendedDataset)
    plain = fit_from(cli, settings, BASE, tmp_path / "base.json")
    extended = fit_from(cli, settings, ALL, tmp_path / "all.json")
    assert "+" not in plain["dataset"]["subset"]
    assert extended["dataset"]["subset"].endswith(f"+{EXTENSION}")
    before, after = plain["strata"][0]["checks"], extended["strata"][0]["checks"]
    assert {c: before[c] for c in OTHERS} == {c: after[c] for c in OTHERS}
    assert (before["R5b"]["status"], after["R5b"]["status"]) == ("no_negatives", "ok")


def _fitted_on(out: str) -> DatasetRef:
    path = Path(out.split("calibration: ")[1].split()[0])
    return load_calibration(path).artifact.dataset


def test_only_a_fit_on_every_calib_clip_and_extension_is_whole(
    cli: CliRunner,
    calls: list[int],
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fit records the population it would take without --clips: a rehearsal on chosen clips,
    even all the base ones (it drops the extension), is not the whole population."""
    use(monkeypatch, ExtendedDataset)
    whole = _fitted_on(devscore(cli)[0])
    picked = [arg for c in BASE.clips for arg in ("--clips", c.clip_id)]
    chosen = _fitted_on(devscore(cli, *picked)[0])
    assert whole.whole_population and not chosen.whole_population
    assert chosen.population_hash == whole.population_hash == whole.clip_ids_hash
    from_all = DatasetRef.model_validate(
        fit_from(cli, settings, ALL, tmp_path / "a.json")["dataset"]
    )
    from_base = DatasetRef.model_validate(
        fit_from(cli, settings, BASE, tmp_path / "b.json")["dataset"]
    )
    assert from_all.whole_population and not from_base.whole_population


def test_an_extension_missing_from_the_cache_stops_the_run(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    use(monkeypatch, ExtendedDataset)
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: _UncachedRunner([]))
    monkeypatch.setattr(app_calibration, "_input_source", lambda session, dataset, level: None)
    result = cli(*FAST, "calibrate", "dev-score", "--dataset", DATASET, "--level", "oracle")
    assert result.code != 0
    assert f"extension {EXTENSION}: {len(EXTRA.clips)} of {len(EXTRA.clips)} clips" in result.err
    assert f"extract run --dataset {DATASET} --subset {EXTENSION}" in result.err
    assert f"--set dataset.subsets.{EXTENSION}.checks_only=[]" in result.err
