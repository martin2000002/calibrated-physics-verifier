"""Script test fixtures: no network, the timing settings and clip factory, and directories of
run_perception_iteration.sh as freeze_query.py select reads them."""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from data_environ import data_dir as data_dir
from data_environ import settings_environ as settings_environ
from iteration_artifact import calibration_text
from network import no_network as no_network
from timing_settings import clip_factory as clip_factory

# final_run.sh's tests drive run_perception_iteration.sh through the sandbox of its own tests, but
# importlib mode does not add this directory to sys.path by itself.
HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ITERATION_FILES = {
    "DEVSCORE_SHA": "devscore.json",
    "CALIBRATION_SHA": "calibration.json",
    "PROFILE_SHA": "calibration/stage_errors.{profile}.json",
    "STAGE_SIGMA_SHA": "calibration/stage_sigma.json",
}


def make_iteration(
    root: Path,
    name: str,
    n_met: int,
    auroc: float | None,
    *,
    device: str = "cpu",
    profile: str = "precise",
    steps: Sequence[int] = (1, 2, 3, 4, 5),
    commit: str = "c" * 40,
    whole: bool = True,
) -> Path:
    """A run_perception_iteration.sh directory: state.env written with printf %q, steps.tsv, the
    files."""
    directory = root / f"{name} {device}"
    (directory / "calibration").mkdir(parents=True)
    devscore = {"commit": commit, "selection": {"n_met": n_met, "tiebreak_auroc_cv": auroc}}
    files = {key: relative.format(profile=profile) for key, relative in ITERATION_FILES.items()}
    contents = {
        files["DEVSCORE_SHA"]: json.dumps(devscore).encode(),
        files["CALIBRATION_SHA"]: calibration_text(name, whole=whole).encode(),
        files["PROFILE_SHA"]: f"profile of {name}".encode(),
        files["STAGE_SIGMA_SHA"]: f"sigma of {name}".encode(),
    }
    for relative, data in contents.items():
        (directory / relative).write_bytes(data)
    state = [("CHAIN_DEVICE", device), ("CHAIN_PROFILE", profile), ("CHAIN_ITER_ID", name)]
    state += [("CHAIN_DEVICE", device)]
    state += [
        (key, hashlib.sha256(contents[relative]).hexdigest()) for key, relative in files.items()
    ]
    (directory / "state.env").write_text("".join(f"{k}={shlex.quote(v)}\n" for k, v in state))
    rows = [f"{n}\tstep\trunning\t0\t-" for n in steps] + [f"{n}\tstep\t0\t9\t-" for n in steps]
    (directory / "steps.tsv").write_text("\n".join(rows) + "\n")
    return directory


@pytest.fixture
def iteration_factory() -> Callable[..., Path]:
    """Directories of run_perception_iteration.sh, as freeze_query.py select reads them."""
    return make_iteration
