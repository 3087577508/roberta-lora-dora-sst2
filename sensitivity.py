"""Post hoc robustness checks on the fixed study. No fitting or model selection."""
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (42, 123, 2026)
METHODS = ("uniform", "early", "late", "dora")
PAIRS = (("early", "uniform"), ("late", "uniform"), ("dora", "uniform"),
         ("early", "dora"), ("late", "dora"), ("late", "early"))


def paired_intervals(deltas, draws=10000, seed=6953):
    """Resample sentences, keeping all models and three fits together per ID.

    deltas has axes sentence, seed, comparison. Intervals condition on the
    observed fits. They do not capture the variability of future retraining.
    """
    rng = np.random.default_rng(seed)
    per_id = deltas.sum(axis=1, dtype=np.int32)
    n, k = per_id.shape
    samples = np.empty((draws, k))
    for start in range(0, draws, 128):
        batch = samples[start:start+128]
        ids = rng.integers(n, size=(len(batch), n))
        batch[:] = per_id[ids].sum(axis=1) * (100 / (n * deltas.shape[1]))
    return np.quantile(samples, [0.025, 0.975], axis=0)


def analyze(root):
    frame = pd.read_csv(root / "examples.csv")
    index = ["idx", "seed", "budget"]
    if len(frame) != 872 * 6 or frame.duplicated(index).any():
        raise ValueError("Incomplete or repeated sentence observations")
    if frame.groupby("idx").label.nunique().ne(1).any():
        raise ValueError("Inconsistent gold labels")
    grid = pd.MultiIndex.from_product(
        [sorted(frame.idx.unique()), SEEDS, (8, 16)], names=index)
    frame = frame.set_index(index).loc[grid]
    correct = frame[list(METHODS)].eq(frame.label, axis=0)
    by_method = {name: correct[name].to_numpy(dtype=np.int8).reshape(872, 3, 2)
                 for name in METHODS}
    contrasts = {}
    for a, b in PAIRS:
        delta = by_method[a] - by_method[b]
        for i, budget in enumerate(("low", "high")):
            contrasts[budget, f"{a} - {b}"] = delta[:, :, i]
        contrasts["interaction", f"{a} - {b}"] = delta[:, :, 1] - delta[:, :, 0]
    for name, matrix in by_method.items():
        contrasts["high - low", name] = matrix[:, :, 1] - matrix[:, :, 0]

    deltas = np.stack(list(contrasts.values()), axis=-1)
    lower, upper = paired_intervals(deltas)
    per_seed = 100 * deltas.mean(axis=0)
    omitted = (per_seed.sum(axis=0) - per_seed) / 2
    result = pd.DataFrame(list(contrasts), columns=["contrast_type", "comparison"])
    result["mean_pp"] = per_seed.mean(axis=0)
    result["lower_pp"] = lower
    result["upper_pp"] = upper
    for i, seed in enumerate(SEEDS):
        result[f"omit_{seed}_pp"] = omitted[i]
    result.to_csv(root / "sensitivity.csv", index=False, float_format="%.8f")

    # Exclude a pair if either clock spans a restart. This cannot remove
    # background load, ordering effects or pauses within an uninterrupted run.
    runs = pd.read_csv(root / "metrics.csv")
    timing = []
    for (budget, seed), group in runs.groupby(["budget", "seed"]):
        g = group.set_index("method")
        for name in METHODS[1:]:
            timing.append(dict(budget=budget, seed=seed, method=name,
                both_uninterrupted=bool(g.loc[[name, "uniform"], "resumes"].eq(0).all()),
                extra_seconds=g.loc[name, "seconds"] - g.loc["uniform", "seconds"],
                extra_GiB=g.loc[name, "peak_GiB"] - g.loc["uniform", "peak_GiB"]))
    pd.DataFrame(timing).to_csv(root / "paired_cost.csv", index=False)
    return result


if __name__ == "__main__":
    print(analyze(Path("results/full")).round(3).to_string(index=False))
