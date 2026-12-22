"""Measure where the selected LoRA models actually changed their weights."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd


def extract(root):
    """Use archived or freshly trained tensors. DoRA also changes magnitudes."""
    import torch
    torch.set_num_threads(2)
    records = []
    for run in pd.read_csv(root / "metrics.csv").itertuples():
        if run.method == "dora":
            continue
        folder = root / f"{run.method}-{run.budget}-{run.seed}"
        path = folder / "best.pt"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != run.selected_sha256:
                raise ValueError(f"Wrong selected checkpoint in {folder}")
        params = torch.load(path, weights_only=True, map_location="cpu")
        for layer in range(12):
            for part in ("query", "value"):
                prefix = f"base_model.model.roberta.encoder.layer.{layer}.attention.self.{part}."
                a, b = (params[prefix + f"lora_{factor}.default.weight"].double()
                        for factor in ("A", "B"))
                # ||2BA||_F^2 = 4 trace((A A^T)(B^T B)). Check the dense product too.
                energy = (4 * ((a @ a.T) * (b.T @ b)).sum()).item()
                dense = (2 * (b @ a)).square().sum().item()
                if energy <= 0 or abs(energy - dense) > 1e-10 * dense:
                    raise ValueError("Invalid update energy")
                records.append(dict(method=run.method, budget=run.budget, seed=run.seed,
                                    layer=layer+1, projection=part, rank=len(a),
                                    squared_norm=energy, selected_sha256=run.selected_sha256))
    pd.DataFrame(records).to_csv(root / "layer_updates.csv", index=False)


def summarize(root):
    """Aggregate within each fit before averaging over the three seeds."""
    rows = pd.read_csv(root / "layer_updates.csv")
    keys = ["budget", "method", "seed"]
    runs = pd.read_csv(root / "metrics.csv").query("method != 'dora'")
    joined = rows.merge(runs[keys + ["selected_sha256"]], how="inner", validate="many_to_one")
    if len(rows) != 432 or len(joined) != 432 or rows.duplicated(keys+["layer","projection"]).any():
        raise ValueError("Expected 18 verified LoRA fits with 24 projections each")
    if not rows.squared_norm.between(0, float("inf"), inclusive="neither").all():
        raise ValueError("Non-positive or non-finite update energy")
    if not rows.layer.isin(range(1, 13)).all() or not rows.projection.isin(["query","value"]).all():
        raise ValueError("Invalid target")
    totals = rows.groupby(keys).squared_norm.sum()
    early = rows[rows.layer <= 6].groupby(keys).squared_norm.sum()
    result = (100 * early / totals).rename("early_share_pct").reset_index()
    result.to_csv(root / "depth_by_seed.csv", index=False, float_format="%.8f")
    return result.groupby(["budget", "method"]).early_share_pct.agg(["mean","std","min","max"])


def plot(root):
    """Compare the nominal and realized distribution of the LoRA updates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    values = pd.read_csv(root / "depth_by_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.0), sharey=True, layout="constrained")
    for ax, budget in zip(axes, (8, 16)):
        for y, (method, assigned, color) in enumerate([
            ("late", 25, "#108269"), ("uniform", 50, "#176996"), ("early", 75, "#bb4e17")
        ]):
            g = values[(values.method == method) & (values.budget == budget)]
            ax.hlines(y, g.early_share_pct.mean(), assigned, color="#afbdc9", lw=2)
            ax.scatter(assigned, y, marker="|", color="black", s=170)
            ax.scatter(g.early_share_pct, y + np.array([-.10, 0, .10]), s=29, color=color)
        ax.set(yticks=[0,1,2], yticklabels=["Late-heavy","Uniform","Early-heavy"],
               xticks=[0,25,50,75,100], xlim=(-2,102), ylim=(-.45,2.45),
               xlabel="Share in layers 1 to 6 (%)")
        ax.set_title(f"{budget*36864:,} adapter weights")
        ax.grid(axis="x", alpha=.22)
        ax.spines[["right","top","left"]].set_visible(False)
    handles = [Line2D([], [], color="black", marker="|", markersize=11, ls="",
                      label="Assigned rank share"),
               Line2D([], [], color="#344457", marker="o", ls="",
                      label="Squared update norm share, one dot per seed")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(root / f"depth.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Read local best.pt files first")
    args = parser.parse_args()
    root = Path("results/full")
    if args.extract:
        extract(root)
    print(summarize(root).round(3))
    plot(root)
