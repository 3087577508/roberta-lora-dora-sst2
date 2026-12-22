"""Recalculate the headline results from saved predictions using only Python."""
import ast
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("results/full")
METHODS = ("uniform", "early", "late", "dora")
SEEDS = (42, 123, 2026)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(actual, expected, name):
    require(math.isclose(actual, float(expected), abs_tol=1e-10), name)


def audit_tensors(rows, method, budget):
    """Derive every expected trainable tensor independently of PEFT."""
    head = "base_model.model.classifier.modules_to_save.default."
    sizes = {"dense.weight": 768*768, "dense.bias": 768,
             "out_proj.weight": 2*768, "out_proj.bias": 2}
    expected = {head+k: (n, None) for k, n in sizes.items()}
    ranks = []
    for layer in range(12):
        offset = budget//2 if layer < 6 else -budget//2
        rank = budget + {"early": offset, "late": -offset, "uniform": 0,
                         "dora": -int(layer % 2 == 0)}[method]
        ranks.append(rank)
        for part in ("query", "value"):
            prefix = f"base_model.model.roberta.encoder.layer.{layer}.attention.self.{part}."
            for factor in ("A", "B"):
                expected[prefix+f"lora_{factor}.default.weight"] = (768*rank, rank)
            if method == "dora":
                expected[prefix+"lora_magnitude_vector.default.weight"] = (768, rank)
    require(len(rows) == len(expected) and {r["name"] for r in rows} == set(expected),
            "Unexpected trainable tensor set")
    for r in rows:
        count, rank = expected[r["name"]]
        require(int(r["count"]) == count and 0 < float(r["gradient_norm"]) < math.inf,
                f"Count or gradient failure in {r['name']}")
        if rank is not None:
            require(float(r["rank"]) == rank and float(r["alpha"]) == 2*rank,
                    f"Rank or alpha failure in {r['name']}")
    return ranks


def check(root=ROOT):
    """Independently verify metrics, paired contrasts, selection and row identity."""
    scores = {}
    decisions = {}
    config = json.loads((root / "config.json").read_text())
    for file in ("run.py", "guard.py"):
        digest = hashlib.sha256((root.parent.parent / file).read_bytes()).hexdigest()
        require(digest == config["hashes"][file], f"Code drift in {file}")
    reference = None
    runs = read(root / "metrics.csv")
    expected = set(itertools.product(METHODS, (8, 16), SEEDS))
    locked = json.loads((root / "locked.json").read_text())
    require(len(runs) == len(locked) == 24, "Run count")
    for row, choice in zip(runs, locked):
        m, b, s = row["method"], int(row["budget"]), int(row["seed"])
        key = (m, b, s)
        require(key == (choice["method"], choice["budget"], choice["seed"]), "Lock order")
        require(row["selected_sha256"] == choice["selected_sha256"], "Checkpoint ID")
        require(int(row["adapter"]) == b * 36864 == int(row["total"]) - 592130, "Budget")
        d = root / f"{m}-{b}-{s}"
        ranks = audit_tensors(read(d / "gradients.csv"), m, b)
        require(ranks == choice["ranks"] == ast.literal_eval(row["ranks"]), "Schedule")
        for field in ("seconds", "peak_GiB", "resumes", "val", "steps"):
            close(float(row[field]), choice[field], field)
        require(row["head"] == choice["head"] and row["order"] == choice["order"], "Pairing")
        history = read(d / "history.csv")
        require([int(h["step"]) for h in history] == list(range(1,5686)), "Training steps")
        require(all(math.isfinite(float(h[k])) for h in history
                    for k in ("loss", "grad_norm", "lr")), "Nonfinite training record")
        trials = [h for h in history if h["eval_accuracy"]]
        require([int(h["step"]) for h in trials] == [1895,3790,5685], "Trials")
        best = max(trials, key=lambda h: float(h["eval_accuracy"]))
        require(int(best["step"]) == choice["best_step"] == int(row["best_step"]), "Selection")
        close(float(best["eval_accuracy"]), row["val"], "Tuning score")
        data = read(d / "predictions.csv")
        labels = [(int(p["idx"]), int(p["label"])) for p in data]
        require(len(labels) == len({i for i,_ in labels}) == 872, "Development IDs")
        if reference is None:
            reference = labels
        require(labels == reference, "Label alignment")
        decisions[key] = [p["label"] == p["pred"] for p in data]
        tp = fp = fn = 0
        for p in data:
            y, pred = int(p["label"]), int(p["pred"])
            pos, neg = float(p["positive"]), float(p["negative"])
            require(y in (0,1) and 0 <= pos <= 1 and 0 <= neg <= 1, "Invalid inputs")
            require(abs(pos + neg - 1) < 1e-5 and pred == int(pos > neg), "Prediction")
            tp += pred == y == 1
            fp += pred > y
            fn += pred < y
        scores[key] = (1-(fp+fn)/872, 2*tp/(2*tp+fp+fn))
        for value, name in zip(scores[key], ("accuracy","f1")):
            close(value, row[name], f"{key} {name}")
    require(set(scores) == expected, "Experimental grid")
    for s in SEEDS:
        for field in ("order","head"):
            require(len({r[field] for r in runs if int(r["seed"])==s}) == 1, field)
    for field in ("order", "head"):
        require(len({r[field] for r in runs}) == 3, "Distinct seed fingerprints")
    changes = read(root / "decision_changes.csv")
    require(len(changes) == 18 and
            {(r["method"], int(r["budget"]), int(r["seed"])) for r in changes}
            == {k for k in expected if k[0] != "uniform"}, "Decision grid")
    for item in changes:
        m, b, s = item["method"], int(item["budget"]), int(item["seed"])
        uniform = decisions["uniform", b, s]
        other = decisions[m, b, s]
        fixed = sum(a and not u for a, u in zip(other, uniform))
        lost = sum(u and not a for a, u in zip(other, uniform))
        require([fixed, lost, fixed-lost] ==
                [int(item[k]) for k in ("corrections", "regressions", "net")], "Decision counts")
    summary = read(root / "summary.csv")
    require(len(summary)==8 and len({(r["budget"],r["method"]) for r in summary})==8, "Summary")
    for row in summary:
        for i, metric in enumerate(("accuracy","f1")):
            values = [scores[row["method"],int(row["budget"]),s][i] for s in SEEDS]
            close(mean(values), row[metric+"_mean"], "Mean")
            close(stdev(values), row[metric+"_std"], "Sample SD")
    paired = read(root / "paired_pp.csv")
    require(len(paired) == len({(r["budget"],r["seed"],r["comparison"]) for r in paired}) == 36, "Pairs")
    names = {"early - uniform", "late - uniform", "dora - uniform",
             "early - dora", "late - dora", "late - early"}
    require({(int(r["budget"]), int(r["seed"]), r["comparison"]) for r in paired}
            == set(itertools.product((8, 16), SEEDS, names)), "Contrast grid")
    for row in paired:
        a, c = row["comparison"].split(" - ")
        b, s = int(row["budget"]), int(row["seed"])
        for i, metric in enumerate(("accuracy_pp","f1_pp")):
            close(100*(scores[a,b,s][i]-scores[c,b,s][i]), row[metric], "Paired difference")
    print("Verified 24 runs, 136,440 updates, 20,928 decisions, 8 summaries and 36 paired contrasts.")


if __name__ == "__main__":
    check()
