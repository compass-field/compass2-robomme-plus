#!/usr/bin/env python3
"""Verify that every task's effective code is byte-exact to its frozen tag.

For each of the 16 tasks this checks, by git object ids (sha1 of the exact bytes and
executable bits of every file):

  disk     programs/<Task> on disk hashes to the frozen tag's tree id (MANIFEST.json)
  commit   the same directory in this repository's HEAD has that tree id (if run in the git checkout)
  dev      optional (--dev-root): the development repository still resolves the tag to the
           same commit and tree

and that harness/plus_sim_client/* (the PlusSim client the frozen runs put on PLUS_SIM_TOOLS)
matches its recorded blob ids, and with --dev-root also the per-task copies <abbr>-plus/tools/.

The program directory is the whole runtime code of a task: the dispatcher starts the entry
point with its working directory inside it, and every in-repo import or data path of the
frozen code is relative to that tree (``Path(__file__)``), so an equal tree id means equal code.

Exit status 0 only if every check passes.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from compass2_plus import tasks  # noqa: E402
from compass2_plus.treehash import blob_id, tree_id  # noqa: E402


def git(*args, cwd=REPO):
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev-root", type=Path, help="directory holding <abbr>-plus/code development repos")
    a = ap.parse_args()
    man = json.loads((REPO / "MANIFEST.json").read_text())
    in_git = git("rev-parse", "--is-inside-work-tree") == "true"
    bad = 0
    print(f"{'task':18s} {'tag':16s} {'commit':10s} {'tree':10s} disk commit dev")
    for t in tasks.TASKS.values():
        m = man["tasks"][t.name]
        assert (m["tag"], m["commit"], m["runner"]) == (t.tag, t.commit, t.runner), t.name
        res = {}
        res["disk"] = tree_id(t.root) == m["tree"] and (t.simdir / t.runner).is_file()
        res["commit"] = (git("rev-parse", f"HEAD:programs/{t.name}") == m["tree"]) if in_git else None
        if a.dev_root:
            code = a.dev_root / f"{t.abbr}-plus" / "code"
            res["dev"] = (git("rev-parse", f"{t.tag}^{{commit}}", cwd=code) == t.commit
                          and git("rev-parse", f"{t.tag}^{{tree}}", cwd=code) == m["tree"])
        else:
            res["dev"] = None
        ok = all(v is not False for v in res.values())
        bad += not ok
        cell = lambda v: "-" if v is None else ("ok" if v else "FAIL")
        print(f"{t.name:18s} {t.tag:16s} {t.commit[:10]} {m['tree'][:10]} {cell(res['disk']):4s} "
              f"{cell(res['commit']):6s} {cell(res['dev'])}")
        if res["disk"] is False and in_git:
            print("    changed files:", git("status", "--porcelain", "--untracked-files=all", "--", f"programs/{t.name}")
                  or "(none tracked; check executable bits and __pycache__-free tree)")
    for name, want in man["sim_client"].items():
        p = tasks.SIM_CLIENT / name
        ok = p.is_file() and blob_id(p.read_bytes()) == want
        if ok and a.dev_root:
            for t in tasks.TASKS.values():
                q = a.dev_root / f"{t.abbr}-plus" / "tools" / name
                if not (q.is_file() and blob_id(q.read_bytes()) == want):
                    ok = False
                    print(f"    {q} differs from harness/plus_sim_client/{name}")
        bad += not ok
        print(f"sim client {name:12s} {want[:10]} {'ok' if ok else 'FAIL'}")
    print("ALL OK" if bad == 0 else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
