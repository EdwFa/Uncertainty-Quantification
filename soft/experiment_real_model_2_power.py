#!/usr/bin/env python3
"""Required size of the control sample for the recalibrated systems of REAL-MODEL-2026-02.

Post hoc and descriptive: it was run after the primary analysis and is not part of
the verification plan. Two calculations, both for the one-image-per-patient set:

1. For every criterion with a Wilson interval: the smallest number of observations
   at which the interval clears the acceptance bound if the point estimate stays
   as observed.
2. Plug-in projection: the control sample is resampled with replacement to
   N in {600, 1200, 2400, 4800} (the grid of the simulation), D_cal is kept fixed,
   and the share of each verdict of the unchanged rule is recorded. The observed
   sample is treated as the population, so the uncertainty of the observed
   estimates themselves is not included.

Run from the repository root:
  PYTHONPATH=soft python3 soft/experiment_real_model_2_power.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from experiment_real_model import write_csv
from experiment_real_model_2 import OUT, PROTOCOL, RULE_PROTOCOL, load_scores
from uncertainty_method.evaluate import evaluate_dataset, true_class_probability
from uncertainty_method.intervals import conformal_quantile, wilson_interval
from uncertainty_method.real_model import load_json
from uncertainty_method.real_model_binary import build_systems

SEED = 20261214
GRID = (600, 1200, 2400, 4800)
REPLICATIONS = 200
BOOTSTRAP = 199


def smallest_n(estimate: float, bound: float, higher: bool, limit: int = 2_000_000) -> int | None:
    """Smallest n at which the Wilson interval of `estimate` clears `bound`; None if it never does."""
    if (higher and estimate <= bound) or (not higher and estimate >= bound):
        return None

    def clears(n: int) -> bool:
        _, low, high = wilson_interval(int(round(estimate * n)), n)
        return low >= bound if higher else high <= bound

    lo, hi = 1, 2
    while not clears(hi):
        lo, hi = hi, hi * 2
        if hi > limit:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if clears(mid):
            hi = mid
        else:
            lo = mid
    while not all(clears(k) for k in range(hi, hi + 25)):
        hi += 1
    return hi


def required_rows(model: str, data: dict, rule: dict, accuracy_min: float) -> list[dict]:
    y, y_hat, u, center = (np.asarray(data[k]) for k in ("y", "y_hat", "u", "center"))
    n = int(y.size)
    tau = float(np.percentile(data["u_cal"], rule["selective_percentile"]))
    accepted = u <= tau
    thresholds = rule["thresholds"]
    q = conformal_quantile(1.0 - true_class_probability(data["y_cal"], data["p_cal"]), float(rule["conformal_alpha"]))
    covered = (1.0 - true_class_probability(y, data["p_hat"])) <= q
    specs = [
        ("accuracy", int(np.sum(y_hat == y)), n, accuracy_min, True),
        ("selective_coverage", int(accepted.sum()), n, thresholds["selective_coverage_min"], True),
        ("selective_risk", int(np.sum(accepted & (y_hat != y))), int(accepted.sum()),
         thresholds["selective_risk_max"], False),
    ]
    for code, label in ((0, "PA"), (1, "AP")):
        m = center == code
        specs.append((f"conformal_{label}", int(np.sum(covered[m])), int(m.sum()),
                      thresholds["conformal_coverage_min"], True))
    rows = []
    for name, successes, denominator, bound, higher in specs:
        estimate, low, high = wilson_interval(successes, denominator)
        needed = smallest_n(estimate, float(bound), higher)
        share = denominator / n
        rows.append({
            "model": model, "criterion": name, "bound": bound, "estimate": estimate, "ci_low": low, "ci_high": high,
            "denominator": denominator, "denominator_needed": needed,
            "control_n": n, "control_n_needed": None if needed is None else math.ceil(needed / share),
        })
    return rows


def projection_rows(model: str, data: dict, rule: dict, rng: np.random.Generator) -> list[dict]:
    fast = dict(rule, bca_replicates=BOOTSTRAP, auc_bootstrap_replicates=BOOTSTRAP)
    n = int(np.asarray(data["y"]).size)
    rows = []
    for size in GRID:
        counts = {"pass": 0, "fail": 0, "inconclusive": 0}
        for _ in range(REPLICATIONS):
            pick = rng.integers(0, n, size=size)
            sample = {k: (np.asarray(v)[pick] if k in ("y", "p_hat", "u", "y_hat", "center") else v)
                      for k, v in data.items()}
            counts[evaluate_dataset(sample, fast, rng)["decision"]] += 1
        row = {"model": model, "n_test": size, "n_replications": REPLICATIONS}
        for key, value in counts.items():
            share = value / REPLICATIONS
            row[f"{key}_share"] = share
            row[f"{key}_mcse"] = math.sqrt(share * (1.0 - share) / REPLICATIONS)
        rows.append(row)
        print(model, size, counts, flush=True)
    return rows


def main() -> None:
    protocol, rule = load_json(PROTOCOL), load_json(RULE_PROTOCOL)
    models = list(protocol["models"])
    table = load_scores(OUT / "real_model2_scores.csv", models)
    mask = table["primary"].astype(bool)
    seed = int(protocol["seed"])
    offsets = protocol["seed_offsets"]
    required, projection = [], []
    for index, model in enumerate(models):
        systems, _ = build_systems(
            table["y"][mask], table[f"logit_{model}"][mask], table[f"raw_{model}"][mask], table["part"][mask],
            table["center"][mask], protocol, float(rule["probability_clip"]),
            seed + int(offsets["random_score"]) + int(offsets["per_model"]) * index)
        base = systems["base_recalibrated"]
        required.extend(required_rows(model, base, rule, float(protocol["rule"]["accuracy_wilson_lower_min"])))
        projection.extend(projection_rows(model, base, rule, np.random.default_rng(SEED + index)))
    write_csv(OUT / "real_model2_required_n.csv", required)
    write_csv(OUT / "real_model2_projection.csv", projection)


if __name__ == "__main__":
    main()
