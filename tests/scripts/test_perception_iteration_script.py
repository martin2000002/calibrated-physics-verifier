"""scripts/h200/run_perception_iteration.sh against a fake interpreter and ``git``."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import re
import subprocess
from pathlib import Path

import pytest
from shell_sandbox import APM_INJECTION, Sandbox, executable

REPO = Path(__file__).resolve().parents[2]
H200 = REPO / "scripts" / "h200"
SCRIPT_NAMES = (
    "_common.sh",
    "_steps.sh",
    "_guards.sh",
    "run_perception_iteration.sh",
    "run_query.py",
    "perception_arms.tsv",
)
TOOLS = (
    "awk", "basename", "bash", "cat", "cp", "cut", "dirname", "env", "flock", "grep", "mkdir",
    "mv", "nproc", "realpath", "sed", "sha256sum", "tee", "touch",
)  # fmt: skip
PREFIX = re.compile(
    r"^--profile [a-z_]+ --device (cpu|cuda) --set runtime\.threads=16 "
    r"(--set extraction\.plan\.[a-z]+=[a-z0-9_]+ )*"
)
CALIB = ("k-calib-1", "k-calib-2")
CLIPS = " ".join(f"--clips {c}" for c in CALIB)
KS = "--dataset kubric_synthetic --subset full"
EXTENSION = "--dataset kubric_synthetic --subset calib_f3_extra"
STORE = "calib-f3-extra-v2"
STORE_SET = f"--set dataset.version={STORE}"
STORE_EXTENSION = "--dataset kubric_synthetic --subset calib_f3_extra_v2"
# The calib and calib_f3_extra listings give two and three clips, and so does the store's
# calib_f3_extra_v2. calib-extensions lists $EXTENSIONS [calib_f3_extra -]. pv calls are logged with
# the paths they see, doctor answers from the environment unless a DOCTOR_* variable overrides a
# line, and stages, stage-sigma and devscore write what they would.
FAKE_PYTHON = r"""#!/bin/bash
CAL="$PHYSVERIFY__PATHS__CALIBRATION_DIR"
if [[ "$1" != -c ]]; then
    printf 'query %s\n' "${*:2}" >> "$CALLS"
    [[ "$*" == *"clips kubric_synthetic full --split calib" ]] && printf 'k-calib-1\nk-calib-2\n'
    [[ "$*" == *"clips kubric_synthetic calib_f3_extra" ]] && printf 'k-ext-1\nk-ext-2\nk-ext-3\n'
    [[ "$*" == *"dataset.version=calib-f3-extra-v2 clips kubric_synthetic calib_f3_extra_v2" ]] \
        && printf 's-ext-1\ns-ext-2\ns-ext-3\n'
    [[ "$*" == *" calib-extensions" ]] && printf '%s\n' "${EXTENSIONS:-calib_f3_extra -}"
    exit 0
fi
shift 2
printf 'pv %s\n' "$*" >> "$CALLS"
printf 'env %s|%s|%s|%s|%s\n' "${CUDA_VISIBLE_DEVICES-unset}" "$PHYSVERIFY__PATHS__CACHE_DIR" \
    "$CAL" "$PHYSVERIFY__PATHS__RUNS_DIR" "$PHYSVERIFY__RUNTIME__HEAVY_LOCK" >> "$CALLS"
printf 'workers %s\n' "$PHYSVERIFY__RUNTIME__WORKERS" >> "$CALLS"
printf 'threads %s|%s|%s|%s\n' "${OMP_NUM_THREADS-unset}" "${MKL_NUM_THREADS-unset}" \
    "${OPENBLAS_NUM_THREADS-unset}" "${DD_INSTRUMENT_SERVICE_WITH_APM-unset}" >> "$CALLS"
new_run() {
    local n
    n=$(( $(cat "$PHYSVERIFY__PATHS__RUNS_DIR/counter" 2>/dev/null || echo 0) + 1 ))
    mkdir -p "$PHYSVERIFY__PATHS__RUNS_DIR/r$n"
    echo "$n" > "$PHYSVERIFY__PATHS__RUNS_DIR/counter"
    RUN="$PHYSVERIFY__PATHS__RUNS_DIR/r$n"
    echo "run: $RUN"
}
case "$*" in
  *" doctor")
    for arg in "$@"; do
        [[ "$arg" == extraction.plan.* && -z "${DOCTOR_DROP_SETS:-}" ]] && echo "source: --set $arg"
    done
    echo "profile: ${DOCTOR_PROFILE:-$2}"
    echo "device: ${DOCTOR_DEVICE:-${4}}"
    echo "workers: ${DOCTOR_WORKERS:-$PHYSVERIFY__RUNTIME__WORKERS}"
    echo "config_dir: ${DOCTOR_CONFIG_DIR:-$REPO_CONFIGS}"
    echo "paths.cache_dir: ${DOCTOR_CACHE_DIR:-$PHYSVERIFY__PATHS__CACHE_DIR} (env)"
    echo "paths.runs_dir: ${DOCTOR_RUNS_DIR:-$PHYSVERIFY__PATHS__RUNS_DIR}"
    echo "paths.calibration_dir: ${DOCTOR_CALIBRATION_DIR:-$CAL}"
    echo "paths.error_profile: ${DOCTOR_ERROR_PROFILE:-$CAL/stage_errors.precise.json}"
    echo "paths.thresholds: ${DOCTOR_THRESHOLDS:-$CAL/thresholds.json}" ;;
  *" extract run "*) exit "${CLIP_EXIT:-0}" ;;
  *" diagnose stages "*)
    new_run; mkdir -p "$CAL"; echo profile > "$CAL/stage_errors.precise.json" ;;
  *" calibrate stage-sigma "*) mkdir -p "$CAL"; echo sigma > "$CAL/stage_sigma.json" ;;
  *" calibrate dev-score "*)
    [[ -z "${DEVSCORE_EXIT:-}" ]] || exit "$DEVSCORE_EXIT"
    new_run
    echo '{"strata": []}' > "$RUN/calibration.json"
    mkdir -p "$(dirname "${!#}")"; echo '{"levels": []}' > "${!#}"
    echo "perceived/precise: 1/9 meet monotonicity and J_cv^lo > 0 (R4_jump);" \
        "AUROC_cv 0.6 [0.5, 0.7]"
    echo "selection (perceived): n_met 1" ;;
esac
exit 0
"""
FAKE_GIT = """#!/bin/bash
case "$*" in
  *" rev-parse HEAD") echo "${HEAD_SHA:-c0ffee1234567}" ;;
  *" status --porcelain "*) printf '%s' "${DIRTY_FILES:-}" ;;
esac
"""
FORBIDDEN = '#!/bin/bash\necho "forbidden $(basename "$0") $*" >> "$CALLS"\n'
EXPECTED = [
    "doctor",
    f"extract run {KS} {CLIPS}",
    f"extract run {EXTENSION}",
    f"diagnose stages {KS} {CLIPS} --write-profile",
    f"extract run --strict-profile {KS} {CLIPS}",
    f"extract run --strict-profile {EXTENSION}",
    f"calibrate stage-sigma {KS}",
]


class IterationSandbox(Sandbox):
    def __init__(self, root: Path) -> None:
        super().__init__(root.resolve(), SCRIPT_NAMES, TOOLS)
        self.data = self.root / "kubric-data"
        self.out = self.root / "iterations" / "it0-baseline-cpu"
        (self.repo / "configs").mkdir()
        executable(self.fakes / "python", FAKE_PYTHON)
        executable(self.fakes / "git", FAKE_GIT)
        for name in ("uv", "nvidia-smi"):
            executable(self.fakes / name, FORBIDDEN)
        self.env.update(
            {
                "REPO_CONFIGS": str(self.repo / "configs"),
                "PHYSVERIFY_H200_ROOT": str(self.root),
                "PHYSVERIFY_H200_ENV": str(self.root / "no-env.sh"),
                "PHYSVERIFY_ITERATION_ID": "it0-baseline",
                "PHYSVERIFY_ITERATION_EXPECT_COMMIT": "c0ffee1",
                "PHYSVERIFY_ITERATION_CACHE_DIR": str(self.root / "cache"),
                "PHYSVERIFY_ITERATION_PYTHON": str(self.fakes / "python"),
            }
        )

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return self.call("run_perception_iteration.sh", *args, **env)

    def pv(self) -> list[str]:
        return [line[3:] for line in self.lines() if line.startswith("pv ")]

    def commands(self) -> list[str]:
        return [PREFIX.sub("", line) for line in self.pv()]

    def state(self) -> dict[str, str]:
        text = (self.out / "state.env").read_text(encoding="utf-8")
        return dict(line.split("=", 1) for line in text.splitlines())


@pytest.fixture
def sandbox(tmp_path: Path) -> IterationSandbox:
    return IterationSandbox(tmp_path)


def _devscore(out: Path) -> str:
    return f"calibrate dev-score {KS} --level both --out {out / 'devscore.json'}"


def test_the_iteration_runs_its_five_steps_on_calib_only(sandbox: IterationSandbox) -> None:
    """The exact sequence, one prefix, calib ids only, every path inside $OUT."""
    result = sandbox.run()
    assert result.returncode == 0, result.stderr
    assert sandbox.commands() == [*EXPECTED, _devscore(sandbox.out)]
    assert all(PREFIX.match(line) for line in sandbox.pv())
    every = " ".join(sandbox.lines())
    assert not re.search(r"evaluate|abstain|--real|physics_iq|pisa_real|forbidden", every)
    assert re.findall(r"--clips (\S+)", every) == [*CALIB] * 3
    out = str(sandbox.out)
    for line in (x for x in sandbox.lines() if x.startswith("env ")):
        cuda, cache, *mine = line[4:].split("|")
        assert cuda == "" and cache == str(sandbox.root / "cache")
        assert all(path.startswith(out + "/") for path in mine)
    state = sandbox.state()
    assert state["CHAIN_DEVICE"] == "cpu" and state["CHAIN_ITER_ID"] == "it0-baseline"
    summary = (sandbox.out / "summary.md").read_text(encoding="utf-8")
    assert state["DEVSCORE_SHA"] in summary and state["CALIBRATION_SHA"] in summary
    assert state["PROFILE_SHA"] in summary and "1/9 meet monotonicity and" in summary
    assert (sandbox.out / "calibration.json").is_file()


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"PHYSVERIFY_ITERATION_ID": ""}, "PHYSVERIFY_ITERATION_ID"),
        ({"PHYSVERIFY_ITERATION_ID": "baseline"}, "PHYSVERIFY_ITERATION_ID"),
        ({"PHYSVERIFY_ITERATION_EXPECT_COMMIT": ""}, "PHYSVERIFY_ITERATION_EXPECT_COMMIT"),
        ({"HEAD_SHA": "deadbeef0000"}, "expected c0ffee1"),
        ({"DIRTY_FILES": " M configs/verifier/sealed.toml\n"}, "uncommitted or untracked"),
        ({"PHYSVERIFY__SEALED__SETS": "[]"}, "PHYSVERIFY__SEALED__SETS"),
        ({"PHYSVERIFY__PATHS__THRESHOLDS": "/t.json"}, "PHYSVERIFY__PATHS__THRESHOLDS"),
        ({"PHYSVERIFY_UNSEAL": "kubric_synthetic:eval"}, "PHYSVERIFY_UNSEAL is set"),
        ({"PHYSVERIFY_UNSEAL_REPEAT": "1"}, "PHYSVERIFY_UNSEAL_REPEAT is set"),
        ({"PHYSVERIFY_CONFIG_DIR": "/other"}, "PHYSVERIFY_CONFIG_DIR"),
        ({"PHYSVERIFY_ITERATION_CACHE_DIR": ""}, "PHYSVERIFY_ITERATION_CACHE_DIR"),
        (
            {"PHYSVERIFY_ITERATION_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "5"},
            "CUDA_VISIBLE_DEVICES",
        ),
        ({"PHYSVERIFY_ITERATION_DEVICE": "tpu"}, "cpu or cuda"),
        ({"PHYSVERIFY_ITERATION_THREADS": "0"}, "PHYSVERIFY_ITERATION_THREADS"),
        ({"PHYSVERIFY_ITERATION_WORKERS": "0"}, "PHYSVERIFY_ITERATION_WORKERS"),
        ({"PHYSVERIFY_ITERATION_WORKERS": "-3"}, "PHYSVERIFY_ITERATION_WORKERS"),
    ],
)
def test_a_startup_guard_stops_before_any_call(
    sandbox: IterationSandbox, env: dict[str, str], message: str
) -> None:
    result = sandbox.run(**env)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert sandbox.pv() == []


@pytest.mark.parametrize(
    "target",
    ["a8v2", "a8v2-cuda/it", "kubric-data/calibration", "kubric-data/runs/x", "kubric-data"],
)
def test_an_output_near_the_chain_or_its_artifacts_is_refused(
    sandbox: IterationSandbox, target: str
) -> None:
    """$OUT, $OUT/calibration and $OUT/runs stay away from the calibration chain's files."""
    result = sandbox.run(PHYSVERIFY_ITERATION_DIR=str(sandbox.root / target))
    assert result.returncode == 2 and "never writes there" in result.stderr, result.stderr
    assert sandbox.pv() == []


def test_local_toml_and_a_held_lock_stop_before_any_call(sandbox: IterationSandbox) -> None:
    local = sandbox.root / "repo" / "configs" / "local.toml"
    local.write_text("", encoding="utf-8")
    assert sandbox.run().returncode == 2
    local.unlink()
    sandbox.out.mkdir(parents=True)
    with (sandbox.out / "run.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = sandbox.run()
    assert result.returncode == 2 and "run.lock" in result.stderr
    assert sandbox.pv() == []


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"DOCTOR_CALIBRATION_DIR": "/elsewhere/calibration"}, "paths.calibration_dir"),
        ({"DOCTOR_RUNS_DIR": "/elsewhere/runs"}, "paths.runs_dir"),
        ({"DOCTOR_ERROR_PROFILE": "/e/stage_errors.precise.json"}, "paths.error_profile"),
        ({"DOCTOR_THRESHOLDS": "/e/thresholds.json"}, "paths.thresholds"),
        ({"DOCTOR_DEVICE": "cuda"}, "device"),
        ({"DOCTOR_PROFILE": "fast"}, "profile"),
        ({"DOCTOR_WORKERS": "3"}, "workers"),
        ({"DOCTOR_CACHE_DIR": "/other/cache"}, "paths.cache_dir"),
        ({"DOCTOR_CONFIG_DIR": "/other/configs"}, "config_dir"),
    ],
)
def test_doctor_must_confirm_the_iteration_paths(
    sandbox: IterationSandbox, env: dict[str, str], message: str
) -> None:
    """Exit 2 after doctor only."""
    result = sandbox.run(**env)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert sandbox.commands() == ["doctor"]


def test_resume_runs_only_the_range_and_needs_the_earlier_steps(sandbox: IterationSandbox) -> None:
    fresh = sandbox.run("3")
    assert fresh.returncode == 2 and "step 1 has not completed" in fresh.stderr
    assert sandbox.pv() == []
    assert sandbox.run("1", "2").returncode == 0
    sandbox.calls.unlink()
    result = sandbox.run("3")
    assert result.returncode == 0, result.stderr
    assert sandbox.commands() == ["doctor", *EXPECTED[4:], _devscore(sandbox.out)]


@pytest.mark.parametrize(
    ("key", "value"),
    [("CHAIN_DEVICE", "cuda"), ("CHAIN_PROFILE", "fast"), ("CHAIN_ITER_ID", "it9")],
)
def test_resume_with_another_device_profile_or_id_is_refused(
    sandbox: IterationSandbox, key: str, value: str
) -> None:
    sandbox.out.mkdir(parents=True)
    (sandbox.out / "state.env").write_text(f"{key}={value}\n", encoding="utf-8")
    result = sandbox.run()
    assert result.returncode == 2 and f"belongs to {key}={value}" in result.stderr
    assert sandbox.pv() == []


def test_a_cuda_iteration_has_its_own_directory_and_device(sandbox: IterationSandbox) -> None:
    result = sandbox.run("1", "3", PHYSVERIFY_ITERATION_DEVICE="cuda", CUDA_VISIBLE_DEVICES="2")
    assert result.returncode == 0, result.stderr
    assert all(line.startswith("env 2|") for line in sandbox.lines() if line.startswith("env "))
    assert sandbox.run("4", "5", PHYSVERIFY_ITERATION_DEVICE="cuda").returncode == 0
    out = sandbox.root / "iterations" / "it0-baseline-cuda"
    assert all("--device cuda" in line for line in sandbox.pv())
    assert (out / "devscore.json").is_file()


@pytest.mark.parametrize(("first", "last"), [("1", "5"), ("3", "4"), ("2", "4")])
def test_a_cuda_range_across_the_last_gpu_step_is_refused(
    sandbox: IterationSandbox, first: str, last: str
) -> None:
    """Steps 4-5 must run outside the GPU lock, so a cuda run never goes from 3 to 4."""
    result = sandbox.run(first, last, PHYSVERIFY_ITERATION_DEVICE="cuda", CUDA_VISIBLE_DEVICES="2")
    assert result.returncode == 2 and "must not mix GPU steps" in result.stderr, result.stderr
    assert sandbox.pv() == []
    assert sandbox.run(first, last).returncode == (0 if first == "1" else 2)


def test_failed_clips_are_noted_and_a_failed_devscore_stops(sandbox: IterationSandbox) -> None:
    assert sandbox.run(CLIP_EXIT="1").returncode == 0
    notes = (sandbox.out / "notes.md").read_text(encoding="utf-8")
    assert "some clips failed (exit 1)" in notes
    other = IterationSandbox(sandbox.root / "second")
    result = other.run(DEVSCORE_EXIT="1")
    assert result.returncode == 1 and "DEVSCORE_SHA" not in other.state()


def test_the_baseline_is_protected_whatever_data_is(sandbox: IterationSandbox) -> None:
    """With another PHYSVERIFY_ITERATION_DATA, kubric-data/calibration is still refused."""
    result = sandbox.run(
        PHYSVERIFY_ITERATION_DATA=str(sandbox.root / "other-data"),
        PHYSVERIFY_ITERATION_DIR=str(sandbox.root / "kubric-data"),
    )
    assert result.returncode == 2 and "never writes there" in result.stderr, result.stderr
    assert sandbox.pv() == []


def test_another_profile_reaches_every_call_and_the_clip_list(sandbox: IterationSandbox) -> None:
    """PHYSVERIFY_ITERATION_PROFILE: every pv call, the calib query and state.env use it."""
    result = sandbox.run(PHYSVERIFY_ITERATION_PROFILE="gpu_strong")
    assert result.returncode == 0, result.stderr
    assert all(line.startswith("--profile gpu_strong ") for line in sandbox.pv())
    queries = [line for line in sandbox.lines() if line.startswith("query ")]
    assert queries == [
        "query --profile gpu_strong clips kubric_synthetic full --split calib",
        "query --profile gpu_strong calib-extensions",
    ]
    assert sandbox.state()["CHAIN_PROFILE"] == "gpu_strong"
    resumed = sandbox.run("5")
    assert resumed.returncode == 2 and "belongs to CHAIN_PROFILE=gpu_strong" in resumed.stderr


def test_a_bad_profile_name_and_an_exported_pv_profile(sandbox: IterationSandbox) -> None:
    """An exported PV_PROFILE never reaches pv; the profile is explicit."""
    bad = sandbox.run(PHYSVERIFY_ITERATION_PROFILE="Gpu;x")
    assert bad.returncode == 2 and "PHYSVERIFY_ITERATION_PROFILE" in bad.stderr
    assert sandbox.run(PV_PROFILE="fast").returncode == 0
    assert all(line.startswith("--profile precise ") for line in sandbox.pv())


def test_the_helpers_ignore_an_exported_pv_profile() -> None:
    """run_human_agreement.sh sources _common.sh and _steps.sh and keeps precise."""
    sources = f'source "{H200 / "_common.sh"}"; source "{H200 / "_steps.sh"}"'
    script = f'set -u; {sources}; echo "$PV_PROFILE"'
    found = subprocess.run(
        ["bash", "-c", script], env={"PV_PROFILE": "fast", "PATH": os.environ["PATH"]},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert found.stdout.strip() == "precise"


def test_the_query_helper_takes_the_profile() -> None:
    spec = importlib.util.spec_from_file_location("run_query_profile", H200 / "run_query.py")
    assert spec is not None and spec.loader is not None
    query = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(query)
    parser = query._parser()
    assert parser.parse_args(["clips", "ds", "full"]).profile == "precise"
    assert parser.parse_args(["--profile", "fast", "clips", "ds", "full"]).profile == "fast"
    assert query.query_settings([], "fast").profile == "fast"


ARM_C = ["--set extraction.plan.depth=vda_large", "--set extraction.plan.contacts=kinematic"]


def test_an_arm_swaps_providers_on_every_call_on_one_gpu(sandbox: IterationSandbox) -> None:
    """PHYSVERIFY_ITERATION_ARM passes its declared swaps to every physverify call, the run is
    CUDA on GPU 0 only, and state.env and the summary name the arm."""
    arm = {"PHYSVERIFY_ITERATION_ID": "it3-c", "PHYSVERIFY_ITERATION_ARM": "it3-c"}
    result = sandbox.run(
        "1", "3", PHYSVERIFY_ITERATION_DEVICE="cuda", CUDA_VISIBLE_DEVICES="0", **arm
    )
    assert result.returncode == 0, result.stderr
    out = sandbox.root / "iterations" / "it3-c-cuda"
    assert all(line.startswith("env 0|") for line in sandbox.lines() if line.startswith("env "))
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert (
        "arm it3-c (extraction.plan.depth=vda_large extraction.plan.contacts=kinematic)" in summary
    )
    assert "CUDA_VISIBLE_DEVICES=0" in summary
    result = sandbox.run("4", "5", PHYSVERIFY_ITERATION_DEVICE="cuda", **arm)
    assert result.returncode == 0, result.stderr
    swaps = " ".join(ARM_C)
    assert all(f"--device cuda --set runtime.threads=16 {swaps} " in line for line in sandbox.pv())
    state = dict(
        line.split("=", 1) for line in (out / "state.env").read_text(encoding="utf-8").splitlines()
    )
    assert state["CHAIN_ARM"] == "it3-c"


def test_the_perception_arms_are_declared() -> None:
    table = (H200 / "perception_arms.tsv").read_text(encoding="utf-8").splitlines()
    arms = dict(line.split("\t") for line in table if line and not line.startswith("#"))
    assert arms == {
        "it3-r": "extraction.plan.depth=vda_small extraction.plan.contacts=proximity",
        "it3-ak": "extraction.plan.depth=vda_small extraction.plan.contacts=kinematic",
        "it3-ap": "extraction.plan.depth=vda_large extraction.plan.contacts=proximity",
        "it3-c": "extraction.plan.depth=vda_large extraction.plan.contacts=kinematic",
        "moge2-depth": "extraction.plan.depth=moge2",
        "moge2-focal": "extraction.plan.depth=moge2 extraction.plan.camera=from_depth",
        "moge2-metric": (
            "extraction.plan.depth=moge2 extraction.plan.camera=from_depth "
            "extraction.plan.scale=metric_depth"
        ),
        "moge2-focal-clip": "extraction.plan.camera=moge2_focal",
        "k": (
            "extraction.plan.depth=vda_large check_variants.R5a=los_tilt "
            "check_variants.R5b=los_ballistic verification.thresholds.R5a=13.28 "
            "verification.threshold_units.R5a=accel_tilt_chi2_4 "
            "calibration.tau_tolerance_units.R5a=accel_tilt_chi2_4"
        ),
        "r3a-ip-h": "check_variants.R3a=image_apex",
    }


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"PHYSVERIFY_ITERATION_ARM": "undeclared-x"}, "not declared exactly once"),
        ({"PHYSVERIFY_ITERATION_ARM": "It3;c"}, "must be an arm name"),
        ({"PHYSVERIFY_ITERATION_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "4"}, "0-3"),
        ({"PHYSVERIFY_ITERATION_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "0,1"}, "0-3"),
        ({"PHYSVERIFY_ITERATION_DEVICE": "cuda"}, "unset"),
    ],
)
def test_an_undeclared_arm_or_a_gpu_outside_0_to_3_stops_before_any_call(
    sandbox: IterationSandbox, env: dict[str, str], message: str
) -> None:
    result = sandbox.run(**env)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert sandbox.pv() == []


def test_a_malformed_swap_and_a_doctor_without_the_swaps_stop(sandbox: IterationSandbox) -> None:
    table = sandbox.scripts / "perception_arms.tsv"
    table.write_text("bad-arm\tchecks.R1.tau=0\n", encoding="utf-8")
    bad = sandbox.run(PHYSVERIFY_ITERATION_ARM="bad-arm")
    assert bad.returncode == 2 and "extraction.plan.<stage>=<provider>" in bad.stderr
    assert sandbox.pv() == []
    table.write_text("ok-arm\textraction.plan.contacts=kinematic\n", encoding="utf-8")
    dropped = sandbox.run(
        PHYSVERIFY_ITERATION_ID="it0-ok-arm",
        PHYSVERIFY_ITERATION_ARM="ok-arm",
        DOCTOR_DROP_SETS="1",
    )
    assert dropped.returncode == 2 and "does not list the arm's override" in dropped.stderr
    assert sandbox.commands() == ["doctor"]


def test_resume_with_another_arm_is_refused(sandbox: IterationSandbox) -> None:
    out = sandbox.root / "iterations" / "it3-arms-cpu"
    first = sandbox.run(
        "1",
        "1",
        PHYSVERIFY_ITERATION_ID="it3-r-it3-ak",
        PHYSVERIFY_ITERATION_ARM="it3-r",
        PHYSVERIFY_ITERATION_DIR=str(out),
    )
    assert first.returncode == 0, first.stderr
    result = sandbox.run(
        "2",
        PHYSVERIFY_ITERATION_ID="it3-r-it3-ak",
        PHYSVERIFY_ITERATION_ARM="it3-ak",
        PHYSVERIFY_ITERATION_DIR=str(out),
    )
    assert result.returncode == 2 and "belongs to CHAIN_ARM=it3-r" in result.stderr


def test_an_arm_needs_an_iteration_id_that_names_it(sandbox: IterationSandbox) -> None:
    """The output directory follows PHYSVERIFY_ITERATION_ID, so it must name the arm."""
    result = sandbox.run(PHYSVERIFY_ITERATION_ID="it0-x", PHYSVERIFY_ITERATION_ARM="it3-c")
    assert result.returncode == 2 and "must contain the arm name" in result.stderr
    assert sandbox.pv() == []


def test_the_worker_count_reaches_every_call(sandbox: IterationSandbox) -> None:
    assert sandbox.run().returncode == 0
    assert {x for x in sandbox.lines() if x.startswith("workers ")} == {"workers 1"}
    other = IterationSandbox(sandbox.root / "second")
    assert other.run(PHYSVERIFY_ITERATION_WORKERS="205").returncode == 0
    assert {x for x in other.lines() if x.startswith("workers ")} == {"workers 205"}
    assert "workers 205" in (other.out / "summary.md").read_text(encoding="utf-8")


def test_several_workers_fork_from_a_one_thread_parent(sandbox: IterationSandbox) -> None:
    """Above one worker every call sees BLAS at one thread and the APM injection off; with one
    worker (no fork) the environment is left as it was."""
    inherited = {
        "OMP_NUM_THREADS": "6",
        "MKL_NUM_THREADS": "7",
        "OPENBLAS_NUM_THREADS": "8",
        APM_INJECTION: "true",
    }
    assert sandbox.run(**inherited).returncode == 0
    unchanged = {"threads 6|7|8|true"}
    assert {x for x in sandbox.lines() if x.startswith("threads ")} == unchanged
    other = IterationSandbox(sandbox.root / "second")
    assert other.run(PHYSVERIFY_ITERATION_WORKERS="5", **inherited).returncode == 0
    assert {x for x in other.lines() if x.startswith("threads ")} == {"threads 1|1|1|false"}


def test_cache_only_cuda_steps_run_with_no_gpu_visible(sandbox: IterationSandbox) -> None:
    """Steps 1-3 on the locked GPU, then 4-5 keep --device cuda (the cache keys) and see no GPU."""
    gpu = sandbox.run("1", "3", PHYSVERIFY_ITERATION_DEVICE="cuda", CUDA_VISIBLE_DEVICES="2")
    assert gpu.returncode == 0, gpu.stderr
    assert all(x.startswith("env 2|") for x in sandbox.lines() if x.startswith("env "))
    sandbox.calls.unlink()
    cpu = sandbox.run("4", "5", PHYSVERIFY_ITERATION_DEVICE="cuda", CUDA_VISIBLE_DEVICES="1")
    assert cpu.returncode == 0, cpu.stderr
    assert all("--device cuda" in line for line in sandbox.pv())
    assert all(x.startswith("env |") for x in sandbox.lines() if x.startswith("env "))
    out = sandbox.root / "iterations" / "it0-baseline-cuda"
    assert (out / "devscore.json").is_file()
    assert sandbox.run("3", PHYSVERIFY_ITERATION_DEVICE="cuda").returncode == 2


def _rehearsal(sandbox: IterationSandbox, *ids: str) -> dict[str, str]:
    clips = sandbox.root / "rehearsal.txt"
    clips.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    return {"PHYSVERIFY_ITERATION_CLIPS_FILE": str(clips)}


@pytest.mark.parametrize(
    ("limit", "extension"),
    [(None, EXTENSION), ("0", None), ("2", f"{EXTENSION} --clips k-ext-1 --clips k-ext-2")],
)
def test_a_clip_list_rehearses_every_step_on_those_clips(
    sandbox: IterationSandbox, limit: str | None, extension: str | None
) -> None:
    env = _rehearsal(sandbox, "k-calib-2")
    if limit is not None:
        env["PHYSVERIFY_ITERATION_EXTENSION_LIMIT"] = limit
    result = sandbox.run(**env)
    assert result.returncode == 0, result.stderr
    one = "--clips k-calib-2"
    strict = [] if extension is None else [f"extract run --strict-profile {extension}"]
    assert sandbox.commands() == [
        "doctor",
        f"extract run {KS} {one}",
        *([] if extension is None else [f"extract run {extension}"]),
        f"diagnose stages {KS} {one} --write-profile",
        f"extract run --strict-profile {KS} {one}",
        *strict,
        f"calibrate stage-sigma {KS} {one}",
        f"calibrate dev-score {KS} {one} --level both --out {sandbox.out / 'devscore.json'}",
    ]
    notes = (sandbox.out / "notes.md").read_text(encoding="utf-8")
    assert "rehearsal on 1 calib clips" in notes and "drop the calib_f3_extra" in notes


def test_an_extension_store_is_extracted_at_its_version(sandbox: IterationSandbox) -> None:
    """A store line of calib-extensions: steps 1 and 3 extract it with --set dataset.version
    before extract run, never calib_f3_extra, and step 5 notes its plan.json sha256."""
    plan = sandbox.data / "synthetic" / STORE / "plan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text("{}", encoding="utf-8")
    result = sandbox.run(EXTENSIONS=f"calib_f3_extra_v2 {STORE}")
    assert result.returncode == 0, result.stderr
    assert sandbox.commands() == [
        "doctor",
        f"extract run {KS} {CLIPS}",
        f"{STORE_SET} extract run {STORE_EXTENSION}",
        f"diagnose stages {KS} {CLIPS} --write-profile",
        f"extract run --strict-profile {KS} {CLIPS}",
        f"{STORE_SET} extract run --strict-profile {STORE_EXTENSION}",
        f"calibrate stage-sigma {KS}",
        _devscore(sandbox.out),
    ]
    assert not any(f"{EXTENSION} " in f"{c} " for c in sandbox.commands())
    notes = (sandbox.out / "notes.md").read_text(encoding="utf-8")
    sha = hashlib.sha256(b"{}").hexdigest()
    assert f"extension store {STORE}: plan.json sha256 {sha}" in notes


def test_every_extension_line_is_extracted_with_its_own_limit(sandbox: IterationSandbox) -> None:
    """Two lines (the base subset and a store) in a rehearsal: each lists and extracts its first N
    clips, the store's listing at its version."""
    env = _rehearsal(sandbox, "k-calib-2")
    lines = f"calib_f3_extra -\ncalib_f3_extra_v2 {STORE}"
    result = sandbox.run(**env, EXTENSIONS=lines, PHYSVERIFY_ITERATION_EXTENSION_LIMIT="2")
    assert result.returncode == 0, result.stderr
    base = f"{EXTENSION} --clips k-ext-1 --clips k-ext-2"
    store = f"{STORE_EXTENSION} --clips s-ext-1 --clips s-ext-2"
    extracts = [c for c in sandbox.commands() if " extract run " in f" {c} "]
    assert extracts == [
        "extract run --dataset kubric_synthetic --subset full --clips k-calib-2",
        f"extract run {base}",
        f"{STORE_SET} extract run {store}",
        "extract run --strict-profile --dataset kubric_synthetic --subset full --clips k-calib-2",
        f"extract run --strict-profile {base}",
        f"{STORE_SET} extract run --strict-profile {store}",
    ]
    queries = [line for line in sandbox.lines() if line.startswith("query ")]
    assert (
        f"query --profile precise {STORE_SET} clips kubric_synthetic calib_f3_extra_v2" in queries
    )
    notes = (sandbox.out / "notes.md").read_text(encoding="utf-8")
    assert "drop the calib_f3_extra calib_f3_extra_v2 extension(s)" in notes


def test_a_resume_with_other_extensions_is_refused(sandbox: IterationSandbox) -> None:
    assert sandbox.run("1", "1").returncode == 0
    result = sandbox.run("2", EXTENSIONS=f"calib_f3_extra_v2 {STORE}")
    assert result.returncode == 2 and "extensions changed" in result.stderr, result.stderr
    assert sandbox.commands()[-1] == "doctor"


@pytest.mark.parametrize(
    ("ids", "env", "message"),
    [
        (("k-calib-1", "k-eval-9"), {}, "not calib clips"),
        ((), {"PHYSVERIFY_ITERATION_EXTENSION_LIMIT": "x"}, "must be a count"),
    ],
)
def test_a_bad_rehearsal_stops_before_any_step(
    sandbox: IterationSandbox, ids: tuple[str, ...], env: dict[str, str], message: str
) -> None:
    result = sandbox.run(**_rehearsal(sandbox, *ids), **env)
    assert result.returncode == 2 and message in result.stderr, result.stderr
    assert sandbox.commands() in ([], ["doctor"])


def test_an_extension_limit_needs_a_clip_list(sandbox: IterationSandbox) -> None:
    result = sandbox.run(PHYSVERIFY_ITERATION_EXTENSION_LIMIT="0")
    assert result.returncode == 2 and "needs PHYSVERIFY_ITERATION_CLIPS_FILE" in result.stderr
    assert sandbox.pv() == []


def test_a_resume_with_another_clip_list_is_refused(sandbox: IterationSandbox) -> None:
    assert sandbox.run("1", "1", **_rehearsal(sandbox, "k-calib-1")).returncode == 0
    result = sandbox.run("2", **_rehearsal(sandbox, "k-calib-2"))
    assert result.returncode == 2 and "belongs to CHAIN_CLIPS" in result.stderr, result.stderr
    assert sandbox.run("2").returncode == 2
