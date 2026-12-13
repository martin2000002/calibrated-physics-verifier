"""``[vlm_comparison]``: the sets, cuts, bootstraps and judges of the verifier-vs-VLM comparison."""

from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import Field, model_validator

from physverify.config.models import Settings
from physverify.core.errors import ConfigError
from physverify.core.models import FrozenModel
from physverify.finetune.scorers.graded import VoteAt

SECTION: Final = "vlm_comparison"
Part = Literal["kubric", "real"]
NullSource = Literal["kubric_clean", "real_clean"]
KUBRIC_CLEAN: Final[NullSource] = "kubric_clean"
REAL_CLEAN: Final[NullSource] = "real_clean"
NullCombine = Literal["pooled", "strictest"]
POOLED: Final[NullCombine] = "pooled"
STRICTEST: Final[NullCombine] = "strictest"


class BootstrapSettings(FrozenModel):
    n: int = Field(ge=1)
    seed: int
    ci: float = Field(gt=0, lt=1)


class JudgeSpec(FrozenModel):
    """A judge plugin of ``generator_comparison.judges`` at its published cut: a clip scored
    below ``cut`` is flagged. ``prompt_file`` (under the judge's code checkout) must hash to
    ``prompt_sha256``."""

    plugin: str
    task: str
    cut: float
    prompt_file: str
    prompt_sha256: str = Field(min_length=64, max_length=64)
    clips_per_call: int = Field(100, ge=1)


class SetSpec(FrozenModel):
    part: Part
    caption: str = Field(min_length=1)


class NullSpec(FrozenModel):
    """How u_B1 is set: the clean clips of its null, the share ``clean_fpr`` of them it may flag,
    and how per-set cuts combine."""

    clean_fpr: float = Field(gt=0, lt=1)
    null_source: NullSource = KUBRIC_CLEAN
    """The clean clips u_B1 is set on: the calibration set's (``kubric_clean``) or every clip of
    the real development sets ``null_datasets`` and the calibration set's (``real_clean``)."""
    null_datasets: tuple[str, ...] = ()
    null_combine: NullCombine = POOLED
    """``strictest`` is the largest per-set cut, so no null set has more than ``clean_fpr`` of its
    clips above it, and a real null takes only this one. ``pooled`` (one cut over every value) is
    left for the calibration null, which has a single set, so there the two are the same."""
    null_min_scored: int = Field(0, ge=0)
    """The clips with a B1 value each null set needs; fewer stops the cut."""

    @model_validator(mode="after")
    def _null_datasets_go_with_real_clean(self) -> Self:
        if (self.null_source == REAL_CLEAN) != bool(self.null_datasets):
            raise ValueError(
                f"null_datasets names the real sets of null_source = '{REAL_CLEAN}', and only of "
                f"it; got null_source {self.null_source!r}, null_datasets {self.null_datasets}"
            )
        repeated = sorted({d for d in self.null_datasets if self.null_datasets.count(d) > 1})
        if repeated:
            raise ValueError(f"null_datasets repeats {repeated}")
        if self.null_source == REAL_CLEAN and self.null_combine != STRICTEST:
            raise ValueError(
                f"null_source = '{REAL_CLEAN}' takes null_combine = '{STRICTEST}': a pooled cut "
                "is pulled down by the largest set"
            )
        return self


class ControlReading(NullSpec):
    """B1 and u_B1 under the first run's configuration, computed in the same call as the
    configured ones: its ``vote``, its null, and the exclusion record read at its
    preregistered bounds. It is described beside the configured reading and never chosen over it."""

    vote: VoteAt


class VlmComparisonSettings(NullSpec):
    max_uninterpretable: float = Field(ge=0, le=1)
    real_fpr: float = Field(gt=0, lt=1)
    real_fpr_upper: float = Field(gt=0, lt=1)
    agreement_partition: str
    pairs: BootstrapSettings
    agreement: BootstrapSettings
    judges: dict[str, JudgeSpec]
    sets: dict[str, SetSpec]
    v3: ControlReading | None = None
    """The first run's configuration (``[vlm_comparison.v3]``); None: no control column."""
    part2_required: tuple[str, ...] = ()
    """The real sets Part 2 needs, each a ``real`` set of ``sets`` and none a null set (u_B1 is
    set on the null sets, so they are in-sample and never judged). Without one of them Part 2 is
    not evaluable. Empty means every real set the comparison reads outside the null."""

    @model_validator(mode="after")
    def _part2_requires_real_sets(self) -> VlmComparisonSettings:
        required = self.part2_required
        repeated = sorted({d for d in required if required.count(d) > 1})
        if repeated:
            raise ValueError(f"part2_required repeats {repeated}")
        unknown = [d for d in required if d not in self.sets or self.sets[d].part != "real"]
        if unknown:
            raise ValueError(f"part2_required names {unknown}, which are not real sets of sets")
        nulls = {*self.null_datasets, *(() if self.v3 is None else self.v3.null_datasets)}
        in_sample = sorted(set(required) & nulls)
        if in_sample:
            raise ValueError(
                f"part2_required names {in_sample}, which u_B1 is set on (null_datasets): "
                "an in-sample set is never judged, so Part 2 would not be evaluable"
            )
        return self

    def judge(self, key: str) -> JudgeSpec:
        found = self.judges.get(key)
        if found is None:
            raise ConfigError(f"[{SECTION}.judges] has no {key!r}; known: {sorted(self.judges)}")
        return found

    def set_of(self, dataset: str, part: Part | None = None) -> SetSpec:
        found = self.sets.get(dataset)
        if found is None or (part is not None and found.part != part):
            known = sorted(k for k, s in self.sets.items() if part is None or s.part == part)
            raise ConfigError(
                f"[{SECTION}.sets] has no {part or ''} set {dataset!r}; known: {known}"
            )
        return found


def load_vlm_comparison(settings: Settings) -> VlmComparisonSettings:
    return settings.section(SECTION, VlmComparisonSettings)
