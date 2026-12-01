"""scripts/h200/run_query.py: the read-only checks the H200 scripts ask of the checkout."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from check_rows import UNCACHED, write_check_rows
from repo_configs import CALIBRATION_FILE, declare

from physverify.app import queries
from physverify.schema.clip import ClipManifest

HELPER = Path(__file__).resolve().parents[2] / "scripts" / "h200" / "run_query.py"
ALLOWED = ({"physics_iq": 54, "pisa_real": 360}, {"physics_iq": 54, "pisa_real": 40})


@pytest.fixture(scope="module")
def query() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_query", HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _evaluation(tmp_path: Path, pisa: int, primary: object) -> Path:
    sets = [{"name": "physics_iq", "n_clips": 54}, {"name": "pisa_real", "n_clips": pisa}]
    path = _write(tmp_path / "evaluation.json", {"real_sets": sets, "h1_primary": primary})
    path.with_suffix(".md").write_text("# Evaluation\n\n## H1 primary (scenes s000)\n\n| x |\n")
    return path


class _Source:
    def __init__(self, clips: Sequence[ClipManifest]) -> None:
        self._clips = clips

    def clips(self, subset: str | None = None) -> Sequence[ClipManifest]:
        return self._clips


def test_clip_ids_filter_by_split(clip_factory: Callable[..., ClipManifest]) -> None:
    source = _Source([clip_factory("b"), clip_factory("a")])
    assert queries.clip_ids(source, "full", None) == ["a", "b"]
    assert queries.clip_ids(source, "full", "eval") == ["a", "b"]
    assert queries.clip_ids(source, "full", "calib") == []


def test_an_allowed_evaluation_prints_its_real_sets_and_primary_section(
    query: ModuleType, tmp_path: Path
) -> None:
    lines = query.evaluation_lines(_evaluation(tmp_path, 40, {"scenes": []}), ALLOWED)
    assert lines[0] == "Real sets: physics_iq 54, pisa_real 40"
    assert lines[2].startswith("## H1 primary") and lines[-1] == "| x |"


def test_an_evaluation_without_the_primary_view_or_with_another_set_is_refused(
    query: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(query.QueryError, match="rerun from 6"):
        query.evaluation_lines(_evaluation(tmp_path, 40, None), ALLOWED)
    with pytest.raises(query.QueryError, match="not in the allowed sets"):
        query.evaluation_lines(_evaluation(tmp_path, 41, {"scenes": []}), ALLOWED)


def test_the_allowed_sets_are_the_preregistered_ones(make_settings: Callable[..., Any]) -> None:
    sets = [dict(s) for s in queries.allowed_real_sets(make_settings())]
    assert sets == [{"physics_iq": 54, "pisa_real": n} for n in (360, 40, 361)]


def test_development_version_is_the_one_declared(
    make_settings: Callable[..., Any], config_dir: Path
) -> None:
    settings = make_settings()
    assert queries.development_version(settings, "kubric_synthetic") == ["v1-precise-hdri-dev"]
    for version in (
        "v2-fresh",
        "v2-dev-b2",
        "v2-dev-b3",
        "v2-dev-b4",
        "v2-dev-b5r3b",
        "v2-dev-b6r3b",
        "v2-dev-b7r3b",
    ):
        assert queries.development_version(settings, "kubric_fresh", version) == [version]
    for dataset in ("pisa_real", "kubric_fresh"):
        with pytest.raises(queries.QueryError, match="not one"):
            queries.development_version(settings, dataset)
    declare(config_dir, CALIBRATION_FILE, "development_sets", '["kubric_fresh@v2-fresh"]')
    assert queries.development_version(make_settings(), "kubric_fresh") == ["v2-fresh"]


def test_development_version_names_one_of_several(
    make_settings: Callable[..., Any], config_dir: Path
) -> None:
    sets = '["kubric_fresh@v2-fresh", "kubric_fresh@v3", "kubric_synthetic@v1-precise-hdri-dev"]'
    declare(config_dir, CALIBRATION_FILE, "development_sets", sets)
    settings = make_settings()
    assert queries.development_version(settings, "kubric_fresh", "v3") == ["v3"]
    assert queries.development_version(settings, "kubric_fresh", "v2-fresh") == ["v2-fresh"]
    for dataset, version in (("kubric_fresh", "v4"), ("kubric_synthetic", "v3")):
        with pytest.raises(queries.QueryError, match=f"does not declare {dataset}@{version}"):
            queries.development_version(settings, dataset, version)


def test_main_names_the_development_version(
    query: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert query.main(["development-version", "kubric_fresh", "v2-fresh"]) == 0
    assert capsys.readouterr().out == "v2-fresh\n"
    assert query.main(["development-version", "kubric_fresh", "v9"]) == 2
    assert "does not declare kubric_fresh@v9" in capsys.readouterr().err


STORE_SET = (
    'calibration.extension_stores=[{version="calib-f3-extra-v2", subset="calib_f3_extra_v2", '
    'checks_only=["R3b"], exclusive=true}]'
)
NO_STORES = "calibration.extension_stores=[]"


def test_calib_extensions_lists_the_configured_store_or_the_base_subset(
    make_settings: Callable[..., Any],
) -> None:
    precise = make_settings(profile="precise")
    assert queries.calib_extensions(precise) == ["calib_f3_extra_v2 calib-f3-extra-v2"]
    no_stores = make_settings(NO_STORES, profile="precise")
    assert queries.calib_extensions(no_stores) == ["calib_f3_extra -"]
    assert queries.calib_extensions(make_settings()) == ["calib_f3_extra -"]


def test_an_exclusive_store_supersedes_the_base_subset(make_settings: Callable[..., Any]) -> None:
    found = queries.calib_extensions(make_settings(STORE_SET))
    assert found == ["calib_f3_extra_v2 calib-f3-extra-v2"]
    shared = STORE_SET.replace("exclusive=true", "exclusive=false")
    found = queries.calib_extensions(make_settings(shared))
    assert found == ["calib_f3_extra -", "calib_f3_extra_v2 calib-f3-extra-v2"]


def test_calib_extensions_refuses_a_partial_cover_or_another_dataset(
    make_settings: Callable[..., Any], query: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    two = 'dataset.subsets.calib_f3_extra.checks_only=["R3b", "R1"]'
    with pytest.raises(queries.QueryError, match="only \\['R3b'\\] are exclusive"):
        queries.calib_extensions(make_settings(STORE_SET, two))
    with pytest.raises(queries.QueryError, match="extend kubric_synthetic only"):
        queries.calib_extensions(make_settings("calibration.dataset=kubric_fresh"))
    assert query.main(["--set", STORE_SET, "--set", two, "calib-extensions"]) == 2
    assert "exclusive to calibration.extension_stores" in capsys.readouterr().err
    assert query.main(["calib-extensions"]) == 0
    assert capsys.readouterr().out == "calib_f3_extra_v2 calib-f3-extra-v2\n"
    assert query.main(["--set", NO_STORES, "calib-extensions"]) == 0
    assert capsys.readouterr().out == "calib_f3_extra -\n"


def test_main_exits_2_with_the_reason(
    query: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert query.main(["run-errors", str(tmp_path / "absent")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_run_errors_passes_a_run_without_errors(tmp_path: Path) -> None:
    write_check_rows(tmp_path / "checks.jsonl")
    assert queries.run_errors(tmp_path)[0].endswith("1 check rows, none with an error")


@pytest.mark.parametrize("error", [UNCACHED, ""])
def test_run_errors_refuses_any_row_with_an_error(tmp_path: Path, error: str) -> None:
    write_check_rows(tmp_path / "checks.jsonl", error=error)
    with pytest.raises(queries.QueryError, match=r"1 check rows .* failed") as raised:
        queries.run_errors(tmp_path)
    assert f"clip R1: {error or '(no message)'}" in str(raised.value)


def test_run_errors_refuses_a_run_without_checks(tmp_path: Path) -> None:
    with pytest.raises(queries.QueryError, match="cannot read"):
        queries.run_errors(tmp_path)
    (tmp_path / "checks.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(queries.QueryError, match="cannot read"):
        queries.run_errors(tmp_path)
