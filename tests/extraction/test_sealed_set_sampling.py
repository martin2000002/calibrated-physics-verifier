"""The sealed sets of the freeze sample exactly like their source dataset, the second run's real
sets like physics_iq, and a development real set like the sealed set of its origin."""

from __future__ import annotations

from pathlib import Path

import pytest
from wiring import resolve_plan

from physverify.app.plugins import PLUGIN_KINDS
from physverify.config.loader import known_profiles, load_settings, read_config_files
from physverify.datasets._idph_dataset import idph_settings
from physverify.schema.clip import frame_step

SOURCE = {
    "kubric_fresh": "kubric_synthetic",
    "kubric_fresh_ood": "kubric_synthetic",
    "kubric_fresh_blind": "kubric_synthetic",
    "physics_iq_views": "physics_iq",
    "objectron_static": "physics_iq",
    "objectron_fresh": "physics_iq",
    "own_real": "physics_iq",
    "idph_collision": "physics_iq",
    "objectron_train": "objectron_fresh",
    "idph_dev": "idph_collision",
}


def _profiles(repo_root: Path) -> list[str]:
    base, _ = read_config_files(repo_root / "configs")
    return sorted(known_profiles(base))


@pytest.mark.parametrize(("dataset", "source"), sorted(SOURCE.items()))
def test_target_fps_follows_source(repo_root: Path, dataset: str, source: str) -> None:
    providers = PLUGIN_KINDS["providers"]()
    profiles = _profiles(repo_root)
    assert {"fast", "precise"} <= set(profiles)
    for profile in profiles:
        settings = load_settings(repo_root / "configs", environ={}, profile=profile)
        mine = resolve_plan(settings, providers, dataset=dataset).sampling
        theirs = resolve_plan(settings, providers, dataset=source).sampling
        assert mine == theirs, profile
        assert mine.target_fps is not None, profile


@pytest.mark.parametrize("dataset", ["idph_collision", "idph_dev"])
def test_the_precise_profile_keeps_every_frame_of_an_idph_clip(
    repo_root: Path, dataset: str
) -> None:
    """Its clips are written at ``fps``: the stage keys are those of the native sampling."""
    settings = load_settings(repo_root / "configs", environ={}, profile="precise")
    sampling = resolve_plan(settings, PLUGIN_KINDS["providers"](), dataset=dataset).sampling
    assert frame_step(idph_settings(settings, dataset).fps, sampling.target_fps) == 1
