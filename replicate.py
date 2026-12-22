"""Run the complete protocol in a clean workspace separate from saved results."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

FILES = ("run.py", "guard.py", "evaluate.py", "analyze.py", "verify.py",
         "prepare.py", "check_results.py", "resume.py", "assets/revisions.json",
         "sensitivity.py", "depth.py", "assets/checksums.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot", "full"), default="smoke",
                        help="Run through this stage. Full executes the 24-run grid.")
    parser.add_argument("--setup-only", action="store_true", help="Copy source files only.")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    destination = base / "replication"
    if destination.is_symlink() or destination.resolve().parent != base:
        raise ValueError("Expected a project-local replication directory")
    for name in FILES:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != (base / name).read_bytes():
                raise RuntimeError(f"Previous run has different source: {name}")
        else:
            shutil.copyfile(base / name, target)
    if args.setup_only:
        return

    def run(*command):
        subprocess.run([sys.executable, "-u", *command], cwd=destination, check=True)

    run("prepare.py")
    for mode in ("smoke", "pilot", "full"):
        run("run.py", mode)
        if mode == args.stage:
            break
    if args.stage == "full":
        run("sensitivity.py")
        run("depth.py", "--extract")
        run("verify.py")
        run("check_results.py")


if __name__ == "__main__":
    main()
