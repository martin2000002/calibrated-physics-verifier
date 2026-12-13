"""freeze.json: the frozen files, the diffs from the iteration, the decision record, the seed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from physverify.calibration.sigma_recalibration import STAGE_SIGMA_FILE
from physverify.checks._base import Check
from physverify.config.models import Settings
from physverify.core.errors import PhysverifyError
from physverify.freeze.diffs import Git, diff_record
from physverify.freeze.errors import QueryError
from physverify.freeze.files import readable_sha256
from physverify.freeze.selection import COMMIT, chosen_candidate, seed_of
from physverify.selective_risk.frozen import look_files
from physverify.verification.scope import check_scope

FREEZE_SCHEMA = "physverify/freeze"
FREEZE_VERSION = "1.0.0"
V1_SKIPPED = "skipped"


@dataclass(frozen=True)
class ManifestInputs:
    selection: Mapping[str, Any]
    record_sha: str
    p2_commit: str
    v1_commit: str | None
    v1_calibration: Path | None
    """Both None: the v1 arm is skipped and freeze.json records ``v1.arm = "skipped"``."""


def frozen_paths(settings: Settings) -> dict[str, Path | None]:
    """What a look judges with (the ledger's freeze, abstention.json in it) and the stage sigma."""
    found: dict[str, Path | None] = {"exclusions": None, **look_files(settings)}
    abstention = found.pop("abstention")
    stage_sigma = settings.paths.calibration_dir / STAGE_SIGMA_FILE
    return {**found, "stage_sigma": stage_sigma, "abstention": abstention}


def artifact_record(paths: Mapping[str, Path | None]) -> dict[str, dict[str, str | None]]:
    """``thresholds`` may be absent (null), and then it has to stay absent."""
    record: dict[str, dict[str, str | None]] = {}
    for label, path in paths.items():
        present = path is not None and path.is_file()
        if not present and label != "thresholds":
            raise QueryError(f"the frozen {label} file {path} is missing")
        sha = readable_sha256(path) if present and path is not None else None
        record[label] = {"path": None if path is None else str(path), "sha256": sha}
    return record


def record_sha(settings: Settings, *, checks: Callable[[], Mapping[str, type[Check]]]) -> str:
    """The decision record's stable hash, the one run_human_agreement.sh's prereg_problem
    compares. ``checks`` builds the registry, so a plugin that fails to load is refused too."""
    try:
        sha = check_scope(settings, checks()).record_sha256
    except PhysverifyError as exc:
        raise QueryError(str(exc)) from exc
    if sha is None:
        raise QueryError("there is no decision record (exclusions decide)")
    return sha


def manifest(
    inputs: ManifestInputs,
    settings: Settings,
    git: Git,
    *,
    record: Callable[[], str],
    now: Callable[[], datetime],
) -> dict[str, Any]:
    """freeze.json. It is refused when the j3 diff (chosen iteration to HEAD) is not empty or the
    record differs.

    ``record`` gives the decision record's hash and ``now`` the UTC time of the freeze."""
    head = git(["rev-parse", "HEAD"]).strip()
    chosen = chosen_candidate(inputs.selection)
    j3 = diff_record(git, "j3", chosen["commit"], head)
    if not j3["empty"]:
        raise QueryError(
            f"j3 diff: {chosen['id']} -> HEAD changes {j3['changed']}; refit, not adopt"
        )
    v1 = v1_record(inputs.v1_commit, inputs.v1_calibration)
    artifacts = artifact_record(frozen_paths(settings))
    if artifacts["calibration"]["sha256"] != chosen["calibration_sha256"]:
        raise QueryError(f"calibration.json is not the full calib fit of {chosen['id']}")
    computed = record()
    if inputs.record_sha != computed:
        raise QueryError(f"exclusions show printed {inputs.record_sha}, the record is {computed}")
    calibration = str(artifacts["calibration"]["sha256"])
    exclusions = str(artifacts["exclusions"]["sha256"])
    return {
        "schema": FREEZE_SCHEMA,
        "version": FREEZE_VERSION,
        "created_utc": now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": head,
        "configs_tree": git(["rev-parse", "HEAD:configs"]).strip(),
        "profile": chosen["profile"],
        "device": chosen["device"],
        "calibration_dir": str(settings.paths.calibration_dir),
        "artifacts": artifacts,
        "record_sha": computed,
        "seed": seed_of(head, calibration, exclusions),
        "selection": dict(inputs.selection),
        "iteration": {"id": chosen["id"], "dir": chosen["dir"], "commit": chosen["commit"]},
        "diffs": {"j3": j3, "j13": diff_record(git, "j13", inputs.p2_commit, head)},
        "v1": v1,
    }


def v1_record(commit: str | None, calibration: Path | None) -> dict[str, str]:
    """The v1 arm's commit and calibration hash, or the recorded skip when both are None."""
    if commit is None and calibration is None:
        return {"arm": V1_SKIPPED}
    if commit is None or calibration is None:
        raise QueryError("give both the v1 commit and the v1 calibration, or skip the v1 arm")
    if not COMMIT.match(commit):
        raise QueryError(f"the v1 commit must be 40 lowercase hex characters: {commit}")
    return {"commit": commit, "calibration_sha256": readable_sha256(calibration)}


def artifact_problems(frozen: Mapping[str, Any], settings: Settings) -> list[str]:
    """Every frozen file still has its sha256 at the path the settings give."""
    recorded = frozen.get("artifacts", {})
    problems = []
    for label, path in frozen_paths(settings).items():
        entry = recorded.get(label)
        if entry is None:
            problems.append(f"the manifest records no {label}")
            continue
        now = readable_sha256(path) if path is not None and path.is_file() else None
        if entry.get("path") != (None if path is None else str(path)):
            problems.append(f"{label} is read from {path}, the manifest froze {entry.get('path')}")
        elif now != entry.get("sha256"):
            problems.append(f"{label} {path} has sha256 {now}, frozen {entry.get('sha256')}")
    return problems
