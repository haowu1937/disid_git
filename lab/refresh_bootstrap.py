"""Fast-forward the runner's clean bootstrap to the dispatched, verified main revision."""
import json
import os
import subprocess
from pathlib import Path

bootstrap = Path(os.environ["DISID_RUNNER_ROOT"]) / "bootstrap"


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


target = git(Path(__file__).resolve().parent, "rev-parse", "HEAD")
before = git(bootstrap, "rev-parse", "HEAD")
if git(bootstrap, "symbolic-ref", "--short", "HEAD") != "main":
    raise RuntimeError("Bootstrap is not on its main branch")
if git(bootstrap, "status", "--porcelain", "--untracked-files=no"):
    raise RuntimeError("Bootstrap contains tracked edits")
git(bootstrap, "merge-base", "--is-ancestor", target, "origin/main")
if subprocess.run(["git", "-C", str(bootstrap), "merge-base", "--is-ancestor", target, before]).returncode != 0:
    git(bootstrap, "merge", "--ff-only", target)
after = git(bootstrap, "rev-parse", "HEAD")
git(bootstrap, "merge-base", "--is-ancestor", target, after)
report = {"previous": before, "requested": target, "installed": after}
(Path(os.environ["LAB_OUTPUT"]) / "bootstrap.json").write_text(json.dumps(report) + "\n")
