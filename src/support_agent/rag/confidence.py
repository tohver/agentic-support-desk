"""Calibrated answer confidence and the decision thresholds (03 §6).

`scripts/calibrate.py` fits a logistic regression on the calibration split of the labelled answer
set and writes `config/calibration.json`: the coefficients plus every graph threshold, each with
the rule that chose it. At run time the prediction is a dot product, so no ML library is needed.
Without a calibration file the graph runs with documented provisional values.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

# The model's own `answerable` flag is not a feature: `answerable=false` never sends an answer
# (a rule), so within the answers the model scores it is constant.
FEATURES = ("top_score_logit", "margin", "groundedness", "classifier_confidence")
_EPS = 1e-4


def logit(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class ConfidenceFeatures:
    """Signals available after the answer and the groundedness check."""

    top_score: float  # best re-rank score (sigmoid, 0..1)
    margin: float  # best minus second-best re-rank score
    groundedness: float  # share of supported answer sentences
    classifier_confidence: float

    def vector(self) -> list[float]:
        """Order of `FEATURES`. Re-rank scores are squashed near 0/1, so the logit is used."""
        return [
            logit(self.top_score),
            self.margin,
            self.groundedness,
            self.classifier_confidence,
        ]


class Calibration(BaseModel):
    """Confidence model and thresholds; serialised to `config/calibration.json`."""

    method: Literal["logistic", "provisional"]
    features: list[str] = Field(default_factory=lambda: list(FEATURES))
    mean: list[float] = Field(default_factory=list)  # standardisation
    scale: list[float] = Field(default_factory=list)
    coef: list[float] = Field(default_factory=list)
    intercept: float = 0.0
    answer_min_confidence: float
    evidence_min_score: float
    classifier_min_confidence: float
    fitted_at: str | None = None
    fitted_on: dict[str, Any] = Field(default_factory=dict)  # data set, split, sizes, models
    rationale: dict[str, str] = Field(default_factory=dict)  # how each threshold was chosen

    @classmethod
    def provisional(cls) -> Calibration:
        """Used when no calibration file exists (tests, first start): top score × groundedness."""
        return cls(
            method="provisional",
            answer_min_confidence=0.02,
            evidence_min_score=0.02,
            classifier_min_confidence=0.6,
            rationale={"all": "provisional values from M5; run scripts/calibrate.py"},
        )

    def confidence(self, f: ConfidenceFeatures) -> float:
        """Probability that the answer is correct and grounded."""
        if self.method == "provisional":
            return round(f.top_score * f.groundedness, 4)
        z = self.intercept + sum(
            c * (x - m) / s
            for c, x, m, s in zip(self.coef, f.vector(), self.mean, self.scale, strict=True)
        )
        return round(1.0 / (1.0 + math.exp(-z)), 4)

    def with_overrides(self, **values: float | None) -> Calibration:
        """Explicit settings (environment) win over the file, e.g. for experiments."""
        update = {k: v for k, v in values.items() if v is not None}
        if not update:
            return self
        rationale = {**self.rationale, **{k: "overridden by environment" for k in update}}
        return self.model_copy(update=update | {"rationale": rationale})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_calibration(path: Path | None, models: dict[str, str] | None = None) -> Calibration:
    """Read the file or fall back to provisional values; warn if it was fitted on other models."""
    if path is None or not path.exists():
        log.warning("no calibration file at %s: using provisional thresholds", path)
        return Calibration.provisional()
    cal = Calibration.model_validate(json.loads(path.read_text(encoding="utf-8")))
    if cal.method == "logistic" and len(cal.coef) != len(FEATURES):
        raise ValueError(f"{path}: expected {len(FEATURES)} coefficients, got {len(cal.coef)}")
    fitted = cal.fitted_on.get("models", {})
    if models:
        changed = {k: (fitted.get(k), v) for k, v in models.items() if fitted.get(k) != v}
        if changed:
            log.warning(
                "calibration was fitted with other models %s: re-run scripts/calibrate.py",
                changed,
            )
    return cal
