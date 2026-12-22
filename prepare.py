"""Verify pinned inputs before use. Development access requires a completed lock."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import requests

ASSETS = Path("assets")
REVISIONS = json.loads((ASSETS / "revisions.json").read_text(encoding="utf-8-sig"))
DIGESTS = json.loads((ASSETS / "checksums.json").read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path, url):
    """Check cached and downloaded files against the original input manifest."""
    expected = DIGESTS[path.as_posix()]
    if path.exists():
        if sha(path) != expected:
            raise ValueError(f"Unexpected cached content in {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with tmp.open("wb") as stream:
            for chunk in response.iter_content(1024**2):
                stream.write(chunk)
    if sha(tmp) != expected:
        raise ValueError(f"Invalid download for {path}")
    tmp.replace(path)
    return path


def parquet(split):
    url = (f"https://huggingface.co/datasets/nyu-mll/glue/resolve/{REVISIONS['data']}"
           f"/sst2/{split}-00000-of-00001.parquet")
    return fetch(ASSETS / f"{split}.parquet", url)


def locked_development(root):
    """Check all selected weights before opening the development partition."""
    rows = json.loads((root / "locked.json").read_text())
    expected = set(itertools.product(("uniform", "early", "late", "dora"),
                                     (8, 16), (42, 123, 2026)))
    if len(rows) != 24 or {(r["method"], r["budget"], r["seed"]) for r in rows} != expected:
        raise ValueError("Incomplete selection grid")
    for row in rows:
        run = root / "{method}-{budget}-{seed}".format(**row)
        if row["steps"] != 5685 or sha(run / "best.pt") != row["selected_sha256"]:
            raise ValueError(f"Invalid selected model in {run}")
    return parquet("validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked", action="store_true", help="Restore completed archive inputs")
    args = parser.parse_args()
    for name in DIGESTS:
        path = Path(name)
        if path.parent == ASSETS / "model":
            fetch(path, f"https://huggingface.co/FacebookAI/roberta-base/resolve/"
                        f"{REVISIONS['model']}/{path.name}")
    parquet("train")
    if args.locked:
        locked_development(Path("results/full"))
