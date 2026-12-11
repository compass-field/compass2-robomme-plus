"""Run one RoboMME-Plus episode with the frozen COMPASS2 program of its task.

    python -m compass2_plus.dispatch list
    python -m compass2_plus.dispatch run <Task> --episode N --out DIR [--revision R] [--no-video]

``run`` checks that ``programs/<Task>`` still hashes to its frozen tag's tree, then
replaces this process with the task's own entry point, exactly as the operator
harness started it:

    cd programs/<Task>/sim/robomme && python <runner> --episode N --revision R --out DIR [--no-video]

Environment given to the program (defaults are the values of the frozen test runs):

    PLUS_SIM_SOCKET       Unix socket of the Plus simulator server (required by the program's PlusSim client)
    PLUS_SIM_TOOLS        harness/plus_sim_client (the PlusSim client the frozen runs used)
    ROBOMME_POLICY_REPO   checkout of RoboMME's policy-learning repo, for openpi_client
    COMPASS_POLICY_PORT   pi0.5 server port on 127.0.0.1 (default 8001)
    COMPASS_LLM_BROKER    compile-LLM broker URL (default http://127.0.0.1:8770)
    COMPILE_MODEL         compile model (default gpt-6.1-sol)
    COMPILE_TIMEOUT       seconds per compile call (default 150)
    COMPILE_RETRIES       compile retries (default 3)
    PYTHONDONTWRITEBYTECODE=1

Development-only switches that the frozen test runs cleared are always removed:
COMPASS_LLM_BROKER_INLINE, ROBOMME_AGENTIC_RUNTIME_POLICY, COMPASS_VPO_VARIANT,
COMPASS_VUS_VARIANT, COMPASS_SIM_SKILLS, COMPILE_BACKOFF. When COMPASS_LLM_BROKER points to a non-local
host (or COMPASS_LLM_FORCE_INLINE=1 is set), COMPASS_LLM_BROKER_INLINE=1 is enabled so tasks that do not
set it internally (VideoPlaceButton) still transmit base64 images rather than local file paths.
PYTHONPATH is removed as well (the frozen runs had none). The pi0.5 host is always 127.0.0.1 in the
programs; eval_plus forwards a remote server to a local port.
"""
import argparse
import os
import sys
from urllib.parse import urlsplit

from . import tasks
from .treehash import tree_id

DEFAULTS = {
    "COMPASS_POLICY_PORT": "8001",
    "COMPASS_LLM_BROKER": "http://127.0.0.1:8770",
    "COMPILE_MODEL": "gpt-6.1-sol",
    "COMPILE_TIMEOUT": "150",
    "COMPILE_RETRIES": "3",
}
CLEARED = ("COMPASS_LLM_BROKER_INLINE", "ROBOMME_AGENTIC_RUNTIME_POLICY", "COMPASS_VPO_VARIANT",
           "COMPASS_VUS_VARIANT", "COMPASS_SIM_SKILLS", "COMPILE_BACKOFF")


def load_manifest():
    import json
    return json.loads((tasks.REPO / "MANIFEST.json").read_text())


def check_program(task):
    want = load_manifest()["tasks"][task.name]["tree"]
    got = tree_id(task.root)
    if got != want:
        raise SystemExit(f"{task.name}: programs/{task.name} hashes to tree {got}, frozen tag "
                         f"{task.tag} is {want}; refusing to run (python tools/verify_programs.py shows the files)")
    return got


def _broker_is_remote(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return bool(host) and host not in ("127.0.0.1", "localhost", "::1")


def program_env(base=None, inline_images=False):
    env = dict(os.environ if base is None else base)
    force_inline = inline_images or env.pop("COMPASS_LLM_FORCE_INLINE", "") == "1"
    for k in CLEARED:
        env.pop(k, None)
    env.pop("PYTHONPATH", None)          # the frozen runs had none; the program's own directory comes first
    for k, v in DEFAULTS.items():
        env.setdefault(k, v)
    if force_inline or _broker_is_remote(env["COMPASS_LLM_BROKER"]):
        env["COMPASS_LLM_BROKER_INLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PLUS_SIM_TOOLS"] = str(tasks.SIM_CLIENT)
    return env


def cmd_list(_):
    for t in tasks.TASKS.values():
        print(f"{t.name:18s} {t.abbr:4s} {t.tag:16s} {t.commit[:10]}  programs/{t.name}/sim/robomme/{t.runner}")


def cmd_run(a):
    task = tasks.get(a.task)
    if not a.no_verify:
        check_program(task)
    revision = a.revision or task.commit
    argv = [a.python, task.runner]
    if task.runner == "plus_run.py":
        argv += ["--task", task.name]
    argv += ["--episode", str(a.episode), "--revision", revision, "--out", str(a.out)]
    if a.no_video:
        argv.append("--no-video")
    env = program_env(inline_images=a.inline_images)
    os.chdir(task.simdir)
    sys.stdout.flush()
    os.execve(a.python, argv, env)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m compass2_plus.dispatch", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the 16 tasks and their programs").set_defaults(fn=cmd_list)
    r = sub.add_parser("run", help="run one episode with the task's frozen program")
    r.add_argument("task", help="Plus task name (e.g. BinFill) or abbreviation (bf)")
    r.add_argument("--episode", type=int, required=True)
    r.add_argument("--out", required=True, help="episode output directory")
    r.add_argument("--revision", help="policy revision recorded by the simulator (default: the task's frozen commit)")
    r.add_argument("--no-video", action="store_true")
    r.add_argument("--inline-images", action="store_true",
                   help="always send base64 images inline to COMPASS_LLM_BROKER (auto-enabled for remote brokers)")
    r.add_argument("--python", default=sys.executable, help="interpreter for the program (default: this one)")
    r.add_argument("--no-verify", action="store_true", help="skip the tree-hash check of the program")
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    if getattr(a, "out", None):
        a.out = os.path.abspath(a.out)
    a.fn(a)


if __name__ == "__main__":
    main()
