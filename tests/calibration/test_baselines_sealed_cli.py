"""``baselines compare`` under the sealed ledger: it looks under the freeze of
``calibrate evaluate``, counts its own lines, and sets u_B1 before its ledger line and writes it
before it reads a looked-at clip, on the calibration set's clean clips, joined on a real null by
real development sets; the first run's configuration is read from the same check results."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pytest
from calibration_cases import CHECKS, config, fit_meta, synthetic_level, synthetic_report
from cli_runner import CliResult, CliRunner
from repo_configs import CALIBRATION_FILE, declare
from steps_sh import steps_read
from test_sealed_cli import (
    DATASET,
    DEV_REAL,
    FAST,
    REPORT,
    SEALED_CALIB,
    UNSEAL,
    SealFixtureDataset,
    _git,
    _register,
    _ReportRunner,
    _versioned,
)
from test_sealed_cli import artifact_text as artifact_text
from test_sealed_cli import checkout as checkout
from test_sealed_cli import evaluate_cli as evaluate_cli
from test_sealed_cli import filed as filed
from test_sealed_cli import fixture_dataset as fixture_dataset
from test_sealed_cli import ledger as ledger
from test_sealed_cli import reached as reached
from test_sealed_cli import sealed_in_files as sealed_in_files
from test_sealed_cli import version as version

from physverify.app import baselines as app_baselines
from physverify.app import calibration as app_calibration
from physverify.app import plugins
from physverify.baselines.records import CUTS_FILE, Cuts, NullSet, PartRows
from physverify.baselines.score_cache import CachedScore, score_file
from physverify.baselines.settings import REAL_CLEAN, STRICTEST
from physverify.baselines.stats import clean_cut
from physverify.calibration.artifact_io import default_artifact_path
from physverify.calibration.fit import FitInputs, fit_calibration
from physverify.calibration.sealed_ledger import read_entries
from physverify.calibration.table import is_perturbed
from physverify.config.models import Settings
from physverify.core.jsonio import read_model
from physverify.schema.checks import CheckResult, InputLevel
from physverify.schema.clip import ClipManifest, Split

VLM_FILE = "studies/vlm_comparison.toml"
FIRST_RUN = {
    "clean_fpr": "0.10",
    "null_source": '"kubric_clean"',
    "null_datasets": "[]",
    "null_combine": '"pooled"',
    "null_min_scored": "0",
    "part2_required": "[]",
}
"""The first run's ``[vlm_comparison]`` null, which these tests start from (the committed one is
the second run's, on real sets the fixture has none of)."""
Compare = Callable[..., CliResult]
KUBRIC_CUTS_KEYS = {
    "u_b1",
    "clean_fpr",
    "n_clean",
    "calibration_dataset",
    "calibration_sha256",
    "excluded_checks",
}


@pytest.fixture(autouse=True)
def compared_set(config_dir: Path) -> None:
    """The fixture dataset as the calibration set and a Kubric set of the comparison, under the
    first run's vote and null, declared in the files ``checkout`` commits."""
    declare(config_dir, CALIBRATION_FILE, "dataset", f'"{DATASET}"')
    declare(config_dir, "verifier/graded_score.toml", "vote", '"centre"')
    for key, value in FIRST_RUN.items():
        declare(config_dir, VLM_FILE, key, value)
    path = config_dir / VLM_FILE
    table = f'\n[vlm_comparison.sets.{DATASET}]\npart = "kubric"\ncaption = "Objects move."\n'
    path.write_text(path.read_text(encoding="utf-8") + table, encoding="utf-8")


@pytest.fixture(scope="module")
def two_strata() -> str:
    levels = tuple(
        synthetic_level(synthetic_report(30, level=level), level)
        for level in (InputLevel.ORACLE, InputLevel.PERCEIVED)
    )
    return fit_calibration(FitInputs(levels, CHECKS, fit_meta()), config(bootstrap=50)).to_json()


@pytest.fixture
def frozen(settings: Settings, two_strata: str) -> Path:
    path = default_artifact_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(two_strata, encoding="utf-8")
    return path


@pytest.fixture
def scores(tmp_path: Path) -> Path:
    root = tmp_path / "scores"
    path = score_file(root, "autoeval", DATASET)
    path.parent.mkdir(parents=True)
    lines = (
        CachedScore(
            clip_id=c.clip_id, video_sha256="v", value=3.0, scale=(1, 5), stamp="s"
        ).model_dump_json()
        for c in REPORT.clips
    )
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return root


@pytest.fixture
def compare(cli: CliRunner, frozen: Path, scores: Path, tmp_path: Path) -> Compare:
    def invoke(*extra: str, artifact: Path = frozen, env: dict[str, str] = UNSEAL) -> CliResult:
        command = ("baselines", "compare", "--part", "kubric", "--dataset", DATASET)
        paths = (
            "--artifact",
            str(artifact),
            "--scores",
            str(scores),
            "--out",
            str(tmp_path / "vlm"),
        )
        return cli(*FAST, *command, *paths, *extra, env=env)

    return invoke


def test_compare_looks_under_the_freeze_of_evaluate(
    evaluate_cli: Callable[..., CliResult],
    compare: Compare,
    frozen: Path,
    ledger: Path,
    tmp_path: Path,
) -> None:
    evaluated = evaluate_cli(artifact=frozen, env=UNSEAL)
    assert evaluated.code == 0, evaluated.err
    for looks in (1, 2):
        result = compare()
        assert result.code == 0, result.err
        part = read_model(PartRows, tmp_path / "vlm" / "kubric.json")
        assert part.looks == looks
    first, *compared = read_entries(ledger)
    assert first.command == "calibrate evaluate"
    assert [e.command for e in compared] == ["baselines compare"] * 2
    assert all(e.freeze == first.freeze and not e.repeat for e in compared)
    assert all(e.artifacts == first.artifacts for e in compared)
    assert part.freeze == first.freeze
    assert {r.clip_id for s in part.sets for r in s.rows} == {c.clip_id for c in REPORT.clips}
    assert "cuts: " in result.out and "comparison: " in result.out


@pytest.mark.usefixtures("evaluate_cli")
def test_the_runners_read_the_paths_compare_and_its_table_print(
    cli: CliRunner, compare: Compare, tmp_path: Path
) -> None:
    compared = compare()
    assert compared.code == 0, compared.err
    rows = _printed(tmp_path, "comparison", compared.out)
    assert rows == tmp_path / "vlm" / "kubric.json"
    out = tmp_path / "table"
    table = cli(*FAST, "final-table", "comparison", "--out", str(out), "--kubric", str(rows))
    assert table.code == 0, table.err
    assert _printed(tmp_path, "comparison table", table.out) == out / "comparison_table.md"


@pytest.mark.usefixtures("evaluate_cli")
def test_u_b1_is_set_before_the_look_and_written_before_a_looked_at_clip_is_read(
    compare: Compare, ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuts = tmp_path / "vlm" / CUTS_FILE
    runs: list[tuple[int, bool, bool]] = []
    reads: list[bool] = []

    class Spy(_ReportRunner):
        def run(self, source: object, clips: Sequence[ClipManifest]) -> Any:
            sealed = any(c.split is Split.EVAL for c in clips)
            runs.append((len(read_entries(ledger)), cuts.is_file(), sealed))
            return super().run(source, clips)

    real_read = app_baselines.read_scores

    def read_scores(path: Path) -> Any:
        reads.append(cuts.is_file())
        return real_read(path)

    monkeypatch.setattr(app_calibration, "_raw_runner", lambda context: Spy())
    monkeypatch.setattr(app_baselines, "read_scores", read_scores)
    result = compare()
    assert result.code == 0, result.err
    assert runs == [(0, False, False), (1, True, True)] and reads == [True]


@pytest.mark.usefixtures("evaluate_cli")
def test_missing_scores_stop_before_the_look(compare: Compare, scores: Path, ledger: Path) -> None:
    score_file(scores, "autoeval", DATASET).unlink()
    result = compare()
    assert result.code == 1 and "baselines score" in result.err
    assert read_entries(ledger) == ()


@pytest.mark.usefixtures("evaluate_cli")
def test_only_the_frozen_artifact_is_compared(
    compare: Compare, frozen: Path, ledger: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other.json"
    other.write_text(frozen.read_text(encoding="utf-8"), encoding="utf-8")
    result = compare(artifact=other)
    assert result.code == 2 and "frozen artifact" in result.err
    assert read_entries(ledger) == ()


@pytest.mark.usefixtures("evaluate_cli")
def test_the_sealed_split_needs_the_variable(compare: Compare, ledger: Path) -> None:
    result = compare(env={})
    assert result.code == 2 and "PHYSVERIFY_UNSEAL" in result.err
    assert read_entries(ledger) == ()


@pytest.mark.usefixtures("evaluate_cli")
@pytest.mark.parametrize("split", [Split.EVAL, Split.CALIB])
def test_clips_are_refused_on_a_sealed_set_before_any_read(
    compare: Compare, ledger: Path, monkeypatch: pytest.MonkeyPatch, split: Split
) -> None:
    """Whatever split the clips are in: no ledger line, no session, no clip listed."""
    reached: list[str] = []
    for name in ("calibration_session", "dataset_for"):
        real = getattr(app_baselines, name)

        def spy(*args: Any, name: str = name, real: Any = real) -> Any:
            reached.append(name)
            return real(*args)

        monkeypatch.setattr(app_baselines, name, spy)
    clip = next(c.clip_id for c in REPORT.clips if c.split is split)
    result = compare("--clips", clip)
    assert result.code == 2 and "--clips narrows development sets only" in result.err
    assert read_entries(ledger) == () and reached == []


@pytest.mark.usefixtures("filed", "evaluate_cli")
def test_clips_narrow_a_development_set_without_a_look(
    compare: Compare, version: Callable[[str], None], ledger: Path, tmp_path: Path
) -> None:
    version("v2")
    clip = next(c.clip_id for c in REPORT.clips if c.split is Split.EVAL)
    result = compare("--clips", clip, env={})
    assert result.code == 0, result.err
    part = read_model(PartRows, tmp_path / "vlm" / "kubric.json")
    assert [r.clip_id for s in part.sets for r in s.rows] == [clip]
    assert read_entries(ledger) == ()


def _printed(tmp_path: Path, label: str, out: str) -> Path:
    """The path ``printed LABEL`` of scripts/h200/_steps.sh reads from ``out``."""
    log = tmp_path / f"{label}.log"
    log.write_text(out, encoding="utf-8")
    return Path(steps_read(log, "printed", label, str(log)))


def null_of(config_dir: Path, checkout: Path, datasets: Sequence[str]) -> None:
    """``null_source = "real_clean"`` on ``datasets``, committed like a reviewed config change."""
    declare(config_dir, VLM_FILE, "null_source", f'"{REAL_CLEAN}"')
    declare(config_dir, VLM_FILE, "null_datasets", json.dumps(list(datasets)))
    declare(config_dir, VLM_FILE, "null_combine", f'"{STRICTEST}"')
    _git(checkout, "commit", "-qam", "real null")


def _clean_real(dataset: str) -> type[SealFixtureDataset]:
    """A real development set standing in under ``dataset``: two clean fixture clips."""
    clean = [c for c in REPORT.clips if not is_perturbed(c.perturbation)][:2]
    clips = tuple(replace(c, dataset=dataset) for c in clean)

    class CleanReal(SealFixtureDataset):
        name: ClassVar[str] = dataset

        def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
            return clips

    return CleanReal


@pytest.fixture
def real_null(config_dir: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kinds: Mapping[str, Any] = plugins.PLUGIN_KINDS
    datasets = kinds["datasets"]
    reals = {name: _clean_real(name) for name in DEV_REAL}
    patched = {**kinds, "datasets": lambda: {**datasets(), **reals}}
    monkeypatch.setattr(plugins, "PLUGIN_KINDS", MappingProxyType(patched))
    null_of(config_dir, checkout, DEV_REAL)


@pytest.mark.usefixtures("evaluate_cli")
def test_the_default_null_writes_the_calibration_set_cuts_as_before(
    compare: Compare, tmp_path: Path
) -> None:
    """And the first run's configuration, read beside it as the control, gives the same cut."""
    result = compare()
    assert result.code == 0, result.err
    cuts = json.loads((tmp_path / "vlm" / CUTS_FILE).read_text(encoding="utf-8"))
    assert set(cuts) == {*KUBRIC_CUTS_KEYS, "vote", "v3"} and cuts["calibration_dataset"] == DATASET
    control = cuts.pop("v3")
    assert control == cuts and cuts["vote"] == "centre"


class _CountingB1:
    """B1 as ``step``, 2 ``step``, ... in call order (the fixture's clips get no graded B1), each
    value recorded with its clip."""

    excluded: frozenset[str] = frozenset()

    def __init__(self, vote: str = "centre", step: float = 0.1) -> None:
        self.vote, self._step = vote, step
        self.calls: list[tuple[str, float]] = []

    def under(self, stratum: object) -> Callable[[Sequence[CheckResult]], float | None]:
        def value(results: Sequence[CheckResult]) -> float | None:
            found = round(self._step * (len(self.calls) + 1), 4)
            self.calls.append((results[0].clip_id, found))
            return found

        return value


@pytest.mark.usefixtures("real_null", "evaluate_cli")
def test_a_real_null_takes_the_strictest_cut_of_its_sets_and_the_calibration_set(
    compare: Compare, ledger: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each real set and the calibration set are run once, before the ledger line and cuts.json:
    B1 0.1, 0.2 on physics_iq, 0.3, 0.4 on pisa_real and then 0.5, 0.6, ... on the
    calibration set's clean clips, the largest values, so the cut is the calibration set's own."""
    cuts_path = tmp_path / "vlm" / CUTS_FILE
    runs: list[tuple[int, bool, frozenset[str]]] = []

    class Spy(_ReportRunner):
        def run(self, source: object, clips: Sequence[ClipManifest]) -> Any:
            runs.append((len(read_entries(ledger)), cuts_path.is_file(), _datasets(clips)))
            return super().run(source, clips)

    monkeypatch.setattr(app_calibration, "_raw_runner", lambda context: Spy())
    monkeypatch.setattr(app_baselines, "verifier_b1", lambda context: _CountingB1())
    result = compare()
    assert result.code == 0, result.err
    assert runs == [
        (0, False, frozenset({"physics_iq"})),
        (0, False, frozenset({"pisa_real"})),
        (0, False, frozenset({DATASET})),
        (1, True, frozenset({DATASET})),
    ]
    cuts = read_model(Cuts, cuts_path)
    clean = sum(not is_perturbed(c.perturbation) and c.split is Split.CALIB for c in REPORT.clips)
    assert cuts.null_source == REAL_CLEAN and cuts.null_combine == STRICTEST
    assert [(s.dataset, s.clips) for s in cuts.null_sets] == [
        *((name, 2) for name in DEV_REAL),
        (DATASET, clean),
    ]
    assert [s.cut for s in cuts.null_sets[:2]] == [0.2, 0.4] and cuts.n_clean == 4 + clean
    calibration = [round(0.1 * k, 3) for k in range(5, 5 + clean)]
    assert cuts.u_b1 == cuts.null_sets[-1].cut == clean_cut(calibration, 0.1)
    assert read_model(PartRows, tmp_path / "vlm" / "kubric.json").cuts == cuts


@pytest.mark.usefixtures("real_null", "evaluate_cli")
def test_a_null_set_short_of_scored_clips_stops_before_the_look(
    compare: Compare,
    config_dir: Path,
    checkout: Path,
    ledger: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two clips with B1 per set against a minimum of three: no cut, no ledger line, so the look
    is not spent."""
    declare(config_dir, VLM_FILE, "null_min_scored", "3")
    _git(checkout, "commit", "-qam", "minimum")
    monkeypatch.setattr(app_baselines, "verifier_b1", lambda context: _CountingB1())
    result = compare()
    assert result.code == 1 and "physics_iq (2), pisa_real (2)" in result.err
    assert not (tmp_path / "vlm" / CUTS_FILE).exists() and read_entries(ledger) == ()


@pytest.mark.usefixtures("evaluate_cli")
@pytest.mark.parametrize("sealed", [SEALED_CALIB, DATASET])
def test_a_sealed_null_set_is_refused_before_any_read(
    compare: Compare,
    config_dir: Path,
    checkout: Path,
    ledger: Path,
    monkeypatch: pytest.MonkeyPatch,
    sealed: str,
) -> None:
    """Sealed whole or by one split: no ledger line, no session, no clip listed."""
    null_of(config_dir, checkout, ("physics_iq", sealed))
    reached: list[str] = []
    for name in ("calibration_session", "dataset_for"):
        real = getattr(app_baselines, name)

        def spy(*args: Any, name: str = name, real: Any = real) -> Any:
            reached.append(name)
            return real(*args)

        monkeypatch.setattr(app_baselines, name, spy)
    result = compare()
    assert result.code == 2, result.err
    assert f"development sets only; sealed: {sealed}" in result.err
    assert read_entries(ledger) == () and reached == []


def _clean_only(dataset: type[SealFixtureDataset]) -> type[SealFixtureDataset]:
    class CleanOnly(dataset):  # type: ignore[valid-type, misc]
        def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
            return [c for c in super().clips(subset) if not is_perturbed(c.perturbation)]

    return CleanOnly


@pytest.mark.usefixtures("filed", "evaluate_cli")
def test_a_declared_development_version_of_a_sealed_set_is_a_null_set(
    compare: Compare,
    config_dir: Path,
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    ledger: Path,
    tmp_path: Path,
) -> None:
    _register(monkeypatch, _clean_only(_versioned("v2")))
    null_of(config_dir, checkout, (DATASET,))
    result = compare(env={})
    assert result.code == 0, result.err
    cuts = read_model(Cuts, tmp_path / "vlm" / CUTS_FILE)
    clean = [c for c in REPORT.clips if not is_perturbed(c.perturbation)]
    calib = sum(c.split is Split.CALIB for c in clean)
    found = NullSet(dataset=DATASET, subset="local", clips=len(clean), n=0, cut=None, flagged=None)
    calibration = found.model_copy(update={"clips": calib})
    assert cuts.null_sets == (found, calibration)
    assert read_entries(ledger) == ()


@pytest.mark.usefixtures("filed", "evaluate_cli")
def test_a_null_set_with_a_perturbed_clip_is_refused_before_the_look(
    compare: Compare,
    config_dir: Path,
    checkout: Path,
    version: Callable[[str], None],
    ledger: Path,
) -> None:
    version("v2")
    null_of(config_dir, checkout, (DATASET,))
    result = compare()
    assert result.code == 2 and f"perturbed clips in ['{DATASET}']" in result.err
    assert read_entries(ledger) == ()


def _datasets(clips: Sequence[ClipManifest]) -> frozenset[str]:
    return frozenset(c.dataset for c in clips)


@pytest.mark.usefixtures("real_null", "evaluate_cli")
def test_the_first_runs_configuration_is_read_in_the_same_call(
    compare: Compare,
    config_dir: Path,
    checkout: Path,
    ledger: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured vote and real null beside the first run's: B1 (v3) under the centre vote,
    its u_B1 the calibration set's own cut at 0.10, every set run once and one ledger line."""
    declare(config_dir, "verifier/graded_score.toml", "vote", '"guaranteed"')
    declare(config_dir, VLM_FILE, "clean_fpr", "0.05")
    _git(checkout, "commit", "-qam", "second run")
    runs: list[frozenset[str]] = []

    class Spy(_ReportRunner):
        def run(self, source: object, clips: Sequence[ClipManifest]) -> Any:
            runs.append(_datasets(clips))
            return super().run(source, clips)

    configured, control = _CountingB1("guaranteed"), _CountingB1(step=0.001)
    votes: list[str] = []

    def control_b1(context: object, vote: str) -> _CountingB1:
        votes.append(vote)
        return control

    monkeypatch.setattr(app_calibration, "_raw_runner", lambda context: Spy())
    monkeypatch.setattr(app_baselines, "verifier_b1", lambda context: configured)
    monkeypatch.setattr(app_baselines, "control_b1", control_b1)
    result = compare()
    assert result.code == 0, result.err
    assert votes == ["centre"] and len(read_entries(ledger)) == 1
    assert runs == [frozenset({name}) for name in (*DEV_REAL, DATASET, DATASET)]
    cuts = read_model(Cuts, tmp_path / "vlm" / CUTS_FILE)
    assert (cuts.vote, cuts.null_source, cuts.clean_fpr) == ("guaranteed", REAL_CLEAN, 0.05)
    v3 = cuts.v3
    assert v3 is not None and v3.vote == "centre" and v3.null_sets == ()
    assert (v3.null_source, v3.clean_fpr) == ("kubric_clean", 0.1)
    calibration, looked = control.calls[: v3.n_clean], dict(control.calls[v3.n_clean :])
    assert v3.u_b1 == clean_cut([v for _, v in calibration], 0.1)
    rows = [r for s in read_model(PartRows, tmp_path / "vlm" / "kubric.json").sets for r in s.rows]
    assert [r.b1_v3 for r in rows] == [looked[r.clip_id] for r in rows]
    configured_looked = dict(configured.calls[-len(rows) :])
    assert [r.b1 for r in rows] == [configured_looked[r.clip_id] for r in rows]
