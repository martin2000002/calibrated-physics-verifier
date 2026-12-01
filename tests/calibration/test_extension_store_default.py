"""Without ``calibration.extension_stores`` the calibration and devscore outputs of the extension
fixtures are byte-identical to the ones recorded before stores existed. The recorded digests are of
the JSON without the keys that name the run or its temporary directory (``created_utc``,
``run_id``, ``commit``, ``config_hash``) and with ``tmp_path`` written as ``<tmp>``."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from calib_cli_cases import (
    ALL,
    BASE,
    FAST,
    CalibRunner,
    DevFixtureDataset,
    ExtendedDataset,
    PlainDataset,
    SubsetRunner,
    run_dir_of,
    use,
)
from calibration_cases import (
    CHECKS,
    DATASET,
    config,
    extension_report,
    fit_meta,
    merged,
    relabelled,
    synthetic_report,
)
from cli_runner import CliRunner
from verify_runs import write_verify_run

from physverify.app import calibration as app_calibration
from physverify.calibration.collect import level_data
from physverify.calibration.dev_score import dev_score
from physverify.calibration.extension import ExtensionScope
from physverify.calibration.fit import FitInputs, LevelData, fit_calibration
from physverify.config.models import Settings
from physverify.schema.checks import InputLevel
from physverify.schema.clip import Split
from physverify.synth.plan import family_of
from physverify.verification.sweep import CheckUnit

GOLDEN = Path(__file__).parent / "golden" / "extension_store_default.json"
RUN_KEYS = frozenset({"created_utc", "run_id", "commit", "config_hash"})
RUN_FILES = ("calibration.json", "devscore.json", "devscore_oof.json")
CONFIG = config(alpha=0.1, folds=3, bootstrap=30)

Outputs = dict[str, str]


def normalised(text: str, tmp: Path) -> str:
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in RUN_KEYS}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            return value.replace(str(tmp), "<tmp>")
        return value

    return json.dumps(clean(json.loads(text)), indent=2, sort_keys=True)


def digests(outputs: Outputs, tmp: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256(normalised(text, tmp).encode("utf-8")).hexdigest()
        for name, text in sorted(outputs.items())
    }


def run_files(run_dir: Path) -> Outputs:
    return {n: (run_dir / n).read_text(encoding="utf-8") for n in RUN_FILES}


def _devscore(cli: CliRunner, *extra: str) -> Outputs:
    result = cli(*FAST, "calibrate", "dev-score", "--dataset", DATASET, "--level", "oracle", *extra)
    assert result.code == 0, result.err
    return run_files(run_dir_of(result.out))


def _runner(monkeypatch: pytest.MonkeyPatch, runner: object) -> None:
    monkeypatch.setattr(app_calibration, "_raw_runner", lambda session: runner)
    monkeypatch.setattr(app_calibration, "_input_source", lambda session, dataset, level: None)


def devscore_cli(cli: CliRunner, monkeypatch: pytest.MonkeyPatch, **_: Any) -> Outputs:
    use(monkeypatch, DevFixtureDataset)
    _runner(monkeypatch, CalibRunner([]))
    return _devscore(cli)


def extension_devscore(
    cli: CliRunner, monkeypatch: pytest.MonkeyPatch, *, dataset: type[PlainDataset], picked: bool
) -> Outputs:
    use(monkeypatch, dataset)
    _runner(monkeypatch, SubsetRunner([]))
    clips = [arg for c in BASE.clips for arg in ("--clips", c.clip_id)] if picked else []
    return _devscore(cli, *clips)


def extension_fit(cli: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Outputs:
    use(monkeypatch, ExtendedDataset)
    _runner(monkeypatch, SubsetRunner([]))
    out = tmp_path / "live.json"
    result = cli(*FAST, "calibrate", "fit", "--dataset", DATASET, "--level", "oracle",
                 "--out", str(out))  # fmt: skip
    assert result.code == 0, result.err
    return {"calibration.json": out.read_text(encoding="utf-8")}


def fit_from_run(
    cli: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    settings: Settings,
    *,
    whole: bool,
) -> Outputs:
    use(monkeypatch, ExtendedDataset)
    out = tmp_path / "from_run.json"
    write_verify_run(settings, out.stem, ALL if whole else BASE)
    result = cli(*FAST, "calibrate", "fit", "--dataset", DATASET, "--from-run", out.stem,
                 "--out", str(out))  # fmt: skip
    assert result.code == 0, result.err
    return {"calibration.json": out.read_text(encoding="utf-8")}


def arm(
    level: InputLevel, scoped: str, *, extended: bool
) -> tuple[LevelData, tuple[CheckUnit, ...]]:
    """The arms of ``test_extension``: R5b, or R5b renamed ``scoped`` (R3b) at ``level``."""
    checks, unit = CHECKS, "dE_over_E"
    base = synthetic_report(n_scenes=18, level=level)
    extra = extension_report(level=level)
    if scoped != "R5b":
        checks = tuple(CheckUnit(scoped, unit) if c.check_id == "R5b" else c for c in CHECKS)
        base, extra = relabelled(base, "R5b", scoped, unit), relabelled(extra, "R5b", scoped, unit)
    if not extended:
        return level_data(level, base, checks, CONFIG, split=Split.CALIB), checks
    scope = ExtensionScope({c.scene_id or "": frozenset({scoped}) for c in extra.clips})
    both = merged(base, extra)
    return level_data(level, both, checks, CONFIG, split=Split.CALIB, scope=scope), checks


def in_memory(level: InputLevel, scoped: str, *, extended: bool) -> Outputs:
    data, checks = arm(level, scoped, extended=extended)
    found = dev_score((data,), checks, fit_meta(), CONFIG, family_of)
    fitted = fit_calibration(FitInputs((data,), checks, fit_meta()), CONFIG)
    return {
        "calibration.json": fitted.to_json(),
        "devscore.json": found.report.to_json(),
        "devscore_oof.json": found.oof.to_json(),
        "devscore_artifact.json": found.artifact.to_json(),
    }


Case = Callable[..., Outputs]
CASES: dict[str, Case] = {
    "cli_devscore": devscore_cli,
    "cli_extension_devscore_plain": lambda **kw: extension_devscore(
        kw["cli"], kw["monkeypatch"], dataset=PlainDataset, picked=False
    ),
    "cli_extension_devscore": lambda **kw: extension_devscore(
        kw["cli"], kw["monkeypatch"], dataset=ExtendedDataset, picked=False
    ),
    "cli_extension_devscore_clips": lambda **kw: extension_devscore(
        kw["cli"], kw["monkeypatch"], dataset=ExtendedDataset, picked=True
    ),
    "cli_extension_fit": lambda **kw: extension_fit(kw["cli"], kw["monkeypatch"], kw["tmp_path"]),
    "cli_fit_from_run_base": lambda **kw: fit_from_run(**kw, whole=False),
    "cli_fit_from_run_all": lambda **kw: fit_from_run(**kw, whole=True),
    **{
        f"unit_{level.value}_{scoped}_{'extended' if extended else 'base'}": (
            lambda level=level, scoped=scoped, extended=extended, **_: in_memory(
                level, scoped, extended=extended
            )
        )
        for level in (InputLevel.ORACLE, InputLevel.PERCEIVED)
        for scoped in ("R5b", "R3b")
        for extended in (False, True)
    },
}


def recorded() -> dict[str, dict[str, str]]:
    loaded: dict[str, dict[str, str]] = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return loaded


@pytest.mark.parametrize("name", sorted(CASES))
def test_outputs_match_the_recorded_digests(
    name: str,
    cli: CliRunner,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outputs = CASES[name](cli=cli, monkeypatch=monkeypatch, tmp_path=tmp_path, settings=settings)
    assert digests(outputs, tmp_path) == recorded()[name]
