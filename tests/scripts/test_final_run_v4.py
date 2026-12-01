"""scripts/h200/final_run.sh with PHYSVERIFY_FINAL_RUN=v4, the second run, against a fake
physverify: its transcript (the second recipe's R3b extension through --r3b, the first recipe's
beside it, the real sets Part 2 requires, with and without own_real, no agreement stage or items),
its rehearsal on the first run's spent sets, and the preflight of its frozen configuration and
pins."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest
from repo_configs import CALIBRATION_FILE, SEALED_FILE, copy_repo_configs, declare
from test_final_run_stages import FRESH_KUBRIC, REHEARSAL_0_TO_8, FinalRunSandbox

from physverify.baselines.settings import load_vlm_comparison
from physverify.calibration.development import require_sealed
from physverify.calibration.sealed_ledger import sealed_settings
from physverify.calibration.settings import calibration_settings
from physverify.config.loader import load_settings

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "h200" / "final_run.sh"
VLM_FILE = "studies/vlm_comparison.toml"
REQUIRED = ("idph_collision", "objectron_fresh")
"""The real sets the second run's freeze commit requires: own_real is not recorded."""
WITH_OWN_REAL = ("own_real", *REQUIRED)
"""The list the freeze commit would fix had own_real's manifest been pinned."""
PINS = {
    "own_real": "manifest_sha256",
    "idph_collision": "manifest_sha256",
    "objectron_fresh": "selection_sha256",
}
SECOND = ("v4-test", "v4-test-r3b-v2", "v4-test-r3b")
CALIB_STORES = ("calib-f3-extra-v2",)
# The plan.json sha256 of each sealed store, written when it was rendered.
PINNED = {
    "v4-test": "07c430d0c6f96a035dc65ef27fe9e352a6ec521e8225d482dac0779444afaf09",
    "v4-test-r3b-v2": "2a326d35b16368a75e67187252073f55a50786c9477d269bf30c119b6aa7273b",
    "v4-test-r3b": "9fb2f5bf07d4ef2da117b9d6cde27e23456c765fa7f5dd37de7fcdfe1270311f",
    "calib-f3-extra-v2": "92c670b17ab5ae0d39578a7373e56d3e7fe8865024d041024857edaf1c882185",
}
RECIPE = "PHYSVERIFY__DATASET__FAMILIES__F3_COLLISION__COLLISION_HEIGHT_RANGE=[0.80, 1.05]"
FINAL_TABLE = "studies/final_table.toml"
REAL_SUBSET = "full"
"""[diagnosis.profiles.precise] subset: the clips compare reads of every real set and null set."""


def null_sets(configs: Path = REPO / "configs") -> tuple[str, ...]:
    return load_vlm_comparison(load_settings(configs, environ={})).null_datasets


def extracted(names: tuple[str, ...]) -> list[str]:
    return [f"extract run --dataset {name} --subset {REAL_SUBSET}" for name in names]


def looks(required: tuple[str, ...]) -> str:
    return ",".join(required)


def real_options(required: tuple[str, ...]) -> str:
    return " ".join(f"--real-dataset {name}" for name in required)


def inputs(run: int) -> str:
    return f"final-table inputs --evaluation $F/runs/r{run}/evaluation.json --preflight {PREFLIGHT}"


def supplementary_look(version: str) -> str:
    return (
        f"PHYSVERIFY_UNSEAL=kubric_fresh --set kubric_fresh.version={version} calibrate evaluate"
        " --artifact $CAL/calibration.json --dataset kubric_fresh --subset eval --no-real"
    )


PREFLIGHT = "$F/table/preflight.json"


def second_run_1_to_10(required: tuple[str, ...]) -> list[str]:
    """Stages 1-10 of the second run (stage 0 recorded as passed); stage 7 makes no call."""
    looked, options = looks(required), real_options(required)
    return [
        "final-table preflight --artifact $CAL/calibration.json --out $F/table/preflight.json",
        "extract run --dataset kubric_fresh --subset eval",
        *(
            f"--set kubric_fresh.version={version} extract run --dataset kubric_fresh --subset eval"
            for version in SECOND[1:]
        ),
        *extracted((*required, *null_sets())),
        (
            "PHYSVERIFY_UNSEAL=kubric_fresh calibrate evaluate --artifact $CAL/calibration.json"
            " --dataset kubric_fresh --subset eval --no-real"
        ),
        inputs(1),
        *(
            line
            for run, version in enumerate(SECOND[1:], start=2)
            for line in (supplementary_look(version), inputs(run))
        ),
        (
            f"PHYSVERIFY_UNSEAL={looked} calibrate evaluate --artifact $CAL/calibration.json"
            f" --dataset kubric_synthetic --subset calib {options}"
        ),
        inputs(4),
        "PHYSVERIFY_UNSEAL=kubric_fresh diagnose attribution --dataset kubric_fresh --subset eval",
        (
            f"PHYSVERIFY_UNSEAL=kubric_fresh --set kubric_fresh.version={SECOND[1]}"
            " diagnose attribution --dataset kubric_fresh --subset eval"
        ),
        (
            f"PHYSVERIFY_UNSEAL=kubric_fresh,{looked} selective-risk curve --dataset kubric_fresh"
            f" --subset eval {options}"
        ),
        (
            "final-table build --out $F/table --kubric $F/runs/r1/evaluation.json"
            " --real $F/runs/r4/evaluation.json --curve $F/runs/r7/abstention_report.json"
            " --preflight $F/table/preflight.json --attribution $F/runs/r5/attribution.json"
            " --r3b $F/runs/r2/evaluation.json"
            " --replication v4-test-r3b=$F/runs/r3/evaluation.json --no-agreement"
            " --attribution-r3b $F/runs/r6/attribution.json --freeze $F/freeze.json"
        ),
        (
            "baselines score --judge autoeval --dataset kubric_fresh --subset eval"
            " --scores $F/vlm/scores --autoeval-root $AUTOEVAL"
        ),
        *(
            f"baselines score --judge autoeval --dataset {name} --scores $F/vlm/scores"
            " --autoeval-root $AUTOEVAL"
            for name in required
        ),
        (
            "PHYSVERIFY_UNSEAL=kubric_fresh baselines compare --part kubric"
            " --artifact $CAL/calibration.json --dataset kubric_fresh --subset eval"
            " --scores $F/vlm/scores --out $F/vlm"
        ),
        (
            f"PHYSVERIFY_UNSEAL={looked} baselines compare --part real"
            f" --artifact $CAL/calibration.json {options} --scores $F/vlm/scores --out $F/vlm"
        ),
        (
            "final-table comparison --out $F/table --kubric $F/vlm/kubric.json"
            " --real $F/vlm/real.json --final-table $F/table/final_table.json"
        ),
    ]


class SecondRunSandbox(FinalRunSandbox):
    """The sandbox under the second run's commit: the committed configs (kubric_fresh reads
    v4-test, the first run's spent renders are development sets, physics_iq_views unsealed), and
    Part 2 requires ``required``, each sealed with its content pinned."""

    def __init__(self, root: Path, required: tuple[str, ...] = REQUIRED) -> None:
        super().__init__(root)
        copy_repo_configs(self.configs)
        listed = "[" + ", ".join(f'"{name}"' for name in required) + "]"
        if re.search(r"(?m)^part2_required = ", self.text(VLM_FILE)):
            declare(self.configs, VLM_FILE, "part2_required", listed)
        else:
            self.edit(VLM_FILE, "real_fpr_upper = 0.20", f"\npart2_required = {listed}")
        for name in required:
            header = f"[vlm_comparison.sets.{name}]"
            if header not in self.text(VLM_FILE):
                self.append(VLM_FILE, f'\n{header}\npart = "real"\ncaption = "c"\n')
            self.pin(name, PINS[name])
        sealed = ["kubric_synthetic:eval", "kubric_fresh", "objectron_static", *WITH_OWN_REAL]
        declare(self.configs, SEALED_FILE, "sets", str(sealed).replace("'", '"'))
        declare(self.configs, FINAL_TABLE, "r3b_row", '"extension"')
        self.final = self.root / "final-v4"
        self.env["PHYSVERIFY_FINAL_RUN"] = "v4"

    def text(self, relative: str) -> str:
        path = self.configs / relative
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def append(self, relative: str, text: str) -> None:
        (self.configs / relative).write_text(self.text(relative) + text, encoding="utf-8")

    def edit(self, relative: str, after: str, text: str) -> None:
        found = self.text(relative)
        assert found.count(after) == 1, after
        (self.configs / relative).write_text(found.replace(after, after + text), encoding="utf-8")

    def pin(self, name: str, key: str) -> None:
        """``[name] key`` set to a sha256, in the dataset's own file (created when absent)."""
        relative, value = f"datasets/{name}.toml", f'"{"a" * 64}"'
        if re.search(rf"(?m)^{key} = ", self.text(relative)):
            declare(self.configs, relative, key, value)
        elif f"[{name}]" in self.text(relative):
            self.edit(relative, f"[{name}]\n", f"{key} = {value}\n")
        else:
            self.append(relative, f"\n[{name}]\n{key} = {value}\n")

    def pin_plans(self, shas: dict[str, str]) -> None:
        """The second run's PLAN_SHA entries of the copied launcher set to ``shas``."""
        script = self.scripts / "final_run.sh"
        text = script.read_text(encoding="utf-8")
        for version, sha in shas.items():
            entry = re.compile(rf"(?m)^( {{12}}\[{re.escape(version)}\]=)[0-9a-f]*$")
            text, count = entry.subn(rf"\g<1>{sha}", text)
            assert count == 1, version
        script.write_text(text, encoding="utf-8")

    def renders(self) -> None:
        """Each v4 render's and calibration store's plan.json on disk, its sha256 pinned in the
        copied launcher."""
        stores = (*SECOND, *CALIB_STORES)
        for version in stores:
            plan = self.plan(version)
            plan.parent.mkdir(parents=True)
            plan.write_text(version, encoding="utf-8")
        self.pin_plans({v: hashlib.sha256(v.encode()).hexdigest() for v in stores})

    def plan(self, version: str) -> Path:
        return self.root / "kubric-data" / "synthetic" / version / "plan.json"

    def notes(self) -> str:
        return (self.final / "run" / "notes.md").read_text(encoding="utf-8")


@pytest.fixture
def second(tmp_path: Path) -> SecondRunSandbox:
    return SecondRunSandbox(tmp_path)


@pytest.mark.parametrize("required", [REQUIRED, WITH_OWN_REAL], ids=["freeze", "with_own_real"])
def test_the_second_run_reads_the_extension_as_r3b_and_skips_the_agreement(
    tmp_path: Path, required: tuple[str, ...]
) -> None:
    second = SecondRunSandbox(tmp_path, required)
    second.preflight_done()
    second.ok("1", "10")
    assert second.commands() == second_run_1_to_10(required)
    assert not [line for line in second.lines() if "run_human_agreement.sh" in line]
    assert "AGREEMENT_ITEMS" not in second.state()
    calibrate = second.runner_env("run_perception_iteration.sh", "PHYSVERIFY_ITERATION_")
    assert calibrate["PHYSVERIFY_ITERATION_ID"] == "it7-v4final"


def test_stage_4_of_the_second_run_extracts_each_null_set_after_the_looked_at_sets(
    tmp_path: Path,
) -> None:
    """Stage 10 reads B1 of every null set from the cache: each is extracted once, unsealed by
    nothing, at the subset compare reads, in the run and in its rehearsal; the first run's stage 4
    is unchanged."""
    second = SecondRunSandbox(tmp_path / "second")
    second.preflight_done()
    second.ok("1", "4")
    nulls = null_sets(second.configs)
    assert nulls and not set(nulls) & set(REQUIRED)
    commands = second.commands()
    assert commands[1:] == [
        "extract run --dataset kubric_fresh --subset eval",
        *(
            f"--set kubric_fresh.version={version} extract run --dataset kubric_fresh --subset eval"
            for version in SECOND[1:]
        ),
        *extracted((*REQUIRED, *nulls)),
    ]
    rehearsal = SecondRunSandbox(tmp_path / "rehearsal")
    rehearsal.rehearse()
    rehearsal.ok("0", "4")
    rehearsed = rehearsal.commands()
    assert rehearsed[-len(nulls) - 1 :] == extracted(("physics_iq_views", *nulls))
    assert not [c for c in commands + rehearsed if "PHYSVERIFY_UNSEAL" in c]
    first = FinalRunSandbox(tmp_path / "first")
    first.rehearse()
    first.ok("0", "4")
    assert first.commands() == REHEARSAL_0_TO_8[:4]


def test_stage_4_of_the_second_run_tolerates_a_failed_clip_of_a_null_set_only(
    tmp_path: Path,
) -> None:
    """A null set is development data compare reads without its failed clips (pisa_real's 0229
    exceeds the frame budget), so its exit 1 is noted, as run_freeze.sh does; a failed clip of a
    real set Part 2 looks at stops the stage."""
    nulls = null_sets()
    assert "pisa_real" in nulls
    tolerant = SecondRunSandbox(tmp_path / "null")
    tolerant.preflight_done()
    tolerant.ok("1", "4", EXTRACT_FAILS="pisa_real")
    assert "step 4 (extract): some clips failed (exit 1)" in tolerant.notes()
    assert tolerant.commands()[-len(nulls) :] == extracted(nulls)
    strict = SecondRunSandbox(tmp_path / "real")
    strict.preflight_done()
    failed = strict.run("1", "4", EXTRACT_FAILS=REQUIRED[0])
    assert failed.returncode == 1 and "step 4 (extract) failed (1)" in failed.stderr
    assert not [c for c in strict.commands() if "--dataset pisa_real" in c]


def test_the_second_rehearsal_reads_the_first_runs_spent_sets(second: SecondRunSandbox) -> None:
    """Development sets of the committed configs, so their reads leave no ledger line."""
    declared = calibration_settings(load_settings(second.configs, environ={})).development_sets
    assert {"kubric_fresh@v3-test", "kubric_fresh@v3-test-r3b"} <= set(declared)
    second.rehearse()
    second.ok("0", "10")
    commands = second.commands()
    looks = [c for c in commands if c.startswith("PHYSVERIFY_UNSEAL=")]
    assert all("v4-test" not in c for c in commands)
    assert "--set kubric_fresh.version=v3-test calibrate evaluate" in looks[0]
    assert "--set kubric_fresh.version=v3-test-r3b calibrate evaluate" in looks[1]
    assert looks[2].startswith("PHYSVERIFY_UNSEAL=physics_iq_views calibrate")
    build = next(c for c in commands if c.startswith("final-table build"))
    assert "--r3b $F/runs/r2/evaluation.json" in build and "--agreement-items" not in build
    assert "--no-agreement --attribution-r3b $F/runs/r5/attribution.json" in build
    assert build.endswith("--dry-run")


def test_the_second_rehearsal_attributes_the_dry_clips_of_each_set(
    second: SecondRunSandbox,
) -> None:
    """PHYSVERIFY_FINAL_DRY_CLIPS names the counted set's clips, _R3B the extension's."""
    second.rehearse()
    second.ok("0", "10", PHYSVERIFY_FINAL_DRY_CLIPS="a b", PHYSVERIFY_FINAL_DRY_CLIPS_R3B="c")
    attributions = [c for c in second.commands() if " diagnose attribution " in c]
    assert [c.split(" --subset eval")[1] for c in attributions] == [
        " --clips a --clips b",
        " --clips c",
    ]
    assert "--set kubric_fresh.version=v3-test-r3b diagnose attribution" in attributions[1]


def test_the_second_rehearsal_judges_real_sets_outside_the_null_and_requires_them(
    second: SecondRunSandbox,
) -> None:
    """Part 2 reaches a verdict: no rehearsal set is one u_B1 is set on, and a --set on
    final-table comparison alone, noted in the summary, makes them the required sets."""
    second.rehearse()
    second.ok("0", "10")
    commands = second.commands()
    real = next(c for c in commands if " --dataset kubric_synthetic --subset calib " in c)
    sets = real.split()[0].removeprefix("PHYSVERIFY_UNSEAL=").split(",")
    frozen = load_vlm_comparison(load_settings(second.configs, environ={}))
    nulls = {*frozen.null_datasets, *(() if frozen.v3 is None else frozen.v3.null_datasets)}
    assert sets and not set(sets) & nulls
    listed = ", ".join(f'"{name}"' for name in sets)
    override = f"vlm_comparison.part2_required=[{listed}]"
    overridden = [c for c in commands if override in c]
    assert [c.split(" final-table comparison ")[0] for c in overridden] == [f"--set {override}"]
    rehearsed = load_settings(second.configs, environ={}, overrides=[override])
    assert load_vlm_comparison(rehearsed).part2_required == tuple(sets)
    summary = (second.final / "run" / "summary.md").read_text(encoding="utf-8")
    assert f"dry run: Part 2 requires the rehearsal's real sets, --set {override}" in summary


def test_the_second_rehearsal_never_reads_its_counted_render(second: SecondRunSandbox) -> None:
    second.rehearse()
    found = second.run(PHYSVERIFY_FINAL_DRY_KUBRIC="v4-test-r3b")
    assert found.returncode == 2 and "development data only" in found.stderr


@pytest.mark.parametrize(
    ("relative", "key", "value", "message"),
    [
        (FRESH_KUBRIC, "version", '"v3-test"', "[kubric_fresh] version is v3-test, not v4-test"),
        (
            SEALED_FILE,
            "sets",
            '["kubric_fresh", "physics_iq_views", "objectron_static"]',
            "physics_iq_views is still in [sealed] sets",
        ),
        (SEALED_FILE, "sets", '["kubric_fresh"]', "objectron_static left [sealed] sets"),
        (FINAL_TABLE, "r3b_row", '"main"', '[final_table] r3b_row is not "extension"'),
    ],
)
def test_the_second_preflight_stops_off_its_frozen_configuration(
    second: SecondRunSandbox, relative: str, key: str, value: str, message: str
) -> None:
    """Checked in a rehearsal too: it runs on the same commit."""
    second.rehearse()
    second.ok("0", "0")
    declare(second.configs, relative, key, value)
    found = second.run("0", "0")
    assert found.returncode == 2 and message in found.stderr
    assert "not frozen as it must be" in found.stderr


def test_the_second_run_pins_the_plans_of_its_stores() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    pinned = dict(re.findall(r"(?m)^ {12}\[([a-z0-9-]+)\]=([0-9a-f]{64})$", text))
    assert pinned == PINNED
    assert f'        R3B_RECIPE="{RECIPE}"' in text


def test_the_second_preflight_needs_every_render_pinned(second: SecondRunSandbox) -> None:
    second.pin_plans(dict.fromkeys(SECOND, ""))
    found = second.run("0", "0")
    assert found.returncode == 2
    assert "no pinned plan.json sha256 for v4-test (PLAN_SHA in final_run.sh)" in found.stderr
    second.renders()
    second.ok("0", "0")
    for version in ("v4-test-r3b-v2", "calib-f3-extra-v2"):
        assert f"render {version}: declared recipe override {RECIPE}" in second.notes()
    assert "render v4-test-r3b:" not in second.notes()


def test_the_second_preflight_checks_the_plan_of_its_calibration_store(
    second: SecondRunSandbox,
) -> None:
    second.renders()
    second.plan(CALIB_STORES[0]).write_text("another render", encoding="utf-8")
    found = second.run("0", "0")
    assert found.returncode == 2
    assert "plan.json of the calibration store calib-f3-extra-v2 changed" in found.stderr


def test_the_second_preflight_needs_a_pin_for_every_store_the_calibration_reads(
    second: SecondRunSandbox,
) -> None:
    """calib-extensions: a store without a CALIB_PLAN_SHA entry stops; the pinned store read is
    not noted; a pin the calibration does not read (the fallback, calib_f3_extra) is noted."""
    second.renders()
    found = second.run("0", "0", EXTENSIONS="calib_f3_extra_v3 calib-f3-extra-v3")
    assert found.returncode == 2
    assert "reads the extension store calib-f3-extra-v3, whose plan.json sha256 is not" in (
        found.stderr
    )
    unread = "calibration store calib-f3-extra-v2: pinned, but the calibration does not read it"
    second.ok("0", "0", EXTENSIONS="calib_f3_extra_v2 calib-f3-extra-v2")
    assert unread not in second.notes()
    (second.final / "run" / "steps.tsv").unlink()
    second.ok("0", "0")
    assert unread in second.notes()


@pytest.mark.parametrize("version", SECOND)
def test_the_second_preflight_stops_on_a_version_declared_for_development(
    second: SecondRunSandbox, version: str
) -> None:
    second.renders()
    listed = re.search(r"(?ms)^development_sets = (\[.*?\])$", second.text(CALIBRATION_FILE))
    assert listed is not None
    declare(
        second.configs,
        CALIBRATION_FILE,
        "development_sets",
        listed.group(1).replace("[", f'["kubric_fresh@{version}", ', 1),
    )
    found = second.run("0", "0")
    assert found.returncode == 2 and "is a declared development set" in found.stderr


def test_the_second_preflight_needs_every_real_set_sealed_and_pinned(
    second: SecondRunSandbox,
) -> None:
    second.renders()
    declare(second.configs, SEALED_FILE, "sets", '["kubric_fresh", "objectron_static"]')
    declare(second.configs, "datasets/objectron_fresh.toml", "selection_sha256", '""')
    found = second.run("0", "0")
    assert found.returncode == 2
    for name in REQUIRED:
        assert f"{name} is not in [sealed] sets" in found.stderr
    assert "[objectron_fresh] selection_sha256 is not pinned" in found.stderr
    assert "[own_real] manifest_sha256 is not pinned" not in found.stderr


def test_the_second_run_needs_its_required_real_sets(second: SecondRunSandbox) -> None:
    declare(second.configs, VLM_FILE, "part2_required", "[]")
    found = second.run("0", "0")
    assert found.returncode == 2 and "part2_required is empty" in found.stderr


def test_an_unknown_run_is_refused(second: SecondRunSandbox) -> None:
    found = second.run("0", "0", PHYSVERIFY_FINAL_RUN="v5")
    assert found.returncode == 2 and "PHYSVERIFY_FINAL_RUN must be v3 or v4" in found.stderr


def test_no_sealed_kubric_version_of_the_second_run_is_a_development_set() -> None:
    """In the committed configs, the ones the second run looks with; its iteration id is one
    run_perception_iteration.sh accepts."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert re.search(r"(?m)^        ITERATION_ID=it7-v4final$", text)
    iteration = (SCRIPT.parent / "run_perception_iteration.sh").read_text(encoding="utf-8")
    pattern = re.search(r"(?m)^ITERATION_ID_PATTERN='([^']+)'$", iteration)
    assert pattern is not None
    matched = ["bash", "-c", '[[ "$1" =~ $2 ]]', "_", "it7-v4final", pattern.group(1)]
    assert subprocess.run(matched, check=False).returncode == 0
    assert re.search(r"(?m)^        COUNTED=v4-test$", text)
    assert re.search(r"(?m)^        SUPPLEMENTARY=\(v4-test-r3b-v2 v4-test-r3b\)$", text)
    assert re.search(r"(?m)^        R3B_VERSION=v4-test-r3b-v2$", text)
    settings = load_settings(REPO / "configs", environ={})
    calibration = calibration_settings(settings)
    assert not {f"kubric_fresh@{v}" for v in SECOND} & set(calibration.development_sets)
    assert "kubric_fresh" in sealed_settings(settings).sets
    for version in SECOND:
        require_sealed(f"kubric_fresh@{version}", calibration)


def test_the_first_run_is_the_default(tmp_path: Path) -> None:
    """Without PHYSVERIFY_FINAL_RUN: the first run's directory, and stage 7 runs."""
    first = FinalRunSandbox(tmp_path)
    first.preflight_done()
    first.ok("1", "7")
    assert first.final == tmp_path.resolve() / "final-v3"
    assert [line for line in first.lines() if "run_human_agreement.sh" in line]
    assert "\nAGREEMENT_ITEMS=" in first.state()
