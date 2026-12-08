"""Freeze the benchmark_io EvaluationStudy that `eval_plus --backend plus` evaluates under.

    # Re-evaluating published frozen programs (no existing development study required):
    <robomme_plus python> compass2_plus/freeze_study.py --root <new study dir>

    # Freezing directly against an existing development study:
    <robomme_plus python> compass2_plus/freeze_study.py --root <new study dir> --dev-study <development study> \
        [--tasks all] [--episodes 0-49] [--artifact-profile full|logs]

A thin wrapper of benchmark_io.evaluation.EvaluationStudy.freeze for all selected tasks: it records the sha256
of every file under programs/ (the frozen solutions) and the test episodes. When --dev-study is omitted, an
empty operator-owned reference Study (0 attempts) is prepared next to --root (<root>_dev_study), matching
benchmark_io.solutions for external re-evaluation of published frozen programs. A frozen study is never overwritten.
Environment: ROBOMME_PLUS_REPO = checkout of RoboMME/robomme_benchmark.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def resolve_bench_repo() -> Path:
    env = os.environ.get("ROBOMME_PLUS_REPO")
    candidates = [Path(env)] if env else [REPO.parent / "robomme_benchmark", Path.cwd() / "robomme_benchmark"]
    for c in candidates:
        if (c / "src" / "robomme_plus").is_dir() and (c / "scripts" / "plus_eval" / "benchmark_io").is_dir():
            return c.resolve()
    raise SystemExit("ROBOMME_PLUS_REPO is not set or does not point to a RoboMME/robomme_benchmark checkout "
                     "(expected src/robomme_plus and scripts/plus_eval/benchmark_io).")


def ensure_reference_study(study_root: Path, method: str, setting: str, budget: int) -> Path:
    import robomme_plus
    from robomme_plus import BenchmarkEnvBuilder
    from benchmark_io.protocol import Study, setting_key, source_fingerprint

    if (study_root / "attempts.sqlite3").is_file():
        return Study.open(study_root).root
    records = {}
    for task in BenchmarkEnvBuilder.get_task_list():
        builder = BenchmarkEnvBuilder(task, dataset="train")
        records[task] = [builder.get_episode_metadata(i) for i in range(builder.get_episode_num())]
    eff_budget = 0 if setting_key(setting) in ("zero-shot", "demo-only") else budget
    study = Study(study_root, method=method, setting=setting, budget=eff_budget, records=records)
    fp = source_fingerprint(Path(robomme_plus.__file__).parent)
    (study.root / "benchmark_source.json").write_text(json.dumps(fp, indent=2))
    (study.root / "study.json").write_text(json.dumps(study.config, indent=2))
    return study.root


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="new frozen EvaluationStudy directory to create")
    p.add_argument("--dev-study", help="existing development Study root (optional; creates <root>_dev_study if omitted)")
    p.add_argument("--method", default="compass2", help="method id when preparing a reference study (default: compass2)")
    p.add_argument("--setting", default="hybrid", help="setting when preparing a reference study (default: hybrid)")
    p.add_argument("--budget", type=int, default=10, help="budget when preparing a reference study (default: 10)")
    p.add_argument("--tasks", default="all")
    p.add_argument("--episodes", default="0-49")
    p.add_argument("--artifact-profile", default="full", choices=("full", "logs"))
    a = p.parse_args(argv)

    bench = resolve_bench_repo()
    sys.path[:0] = [str(bench / "src"), str(bench / "scripts" / "plus_eval"), str(REPO)]
    import robomme_plus  # noqa: E402
    from benchmark_io.evaluation import EvaluationStudy  # noqa: E402
    from compass2_plus import tasks  # noqa: E402
    from compass2_plus.eval_plus import parse_eps  # noqa: E402

    root = Path(a.root).resolve()
    if root.exists():
        raise SystemExit(f"Frozen study target already exists, refusing to overwrite: {root}")
    sel = list(tasks.TASKS) if a.tasks == "all" else [tasks.get(t).name for t in a.tasks.split(",")]
    eps = parse_eps(a.episodes)
    dev_study = (Path(a.dev_study).resolve() if a.dev_study
                 else ensure_reference_study(root.with_name(root.name + "_dev_study"), a.method, a.setting, a.budget))
    s = EvaluationStudy.freeze(root, development_study=dev_study, policy_directory=REPO / "programs",
                               episodes={t: eps for t in sel}, benchmark_root=Path(robomme_plus.__file__).parent,
                               artifact_profile=a.artifact_profile)
    print(json.dumps(dict(root=str(s.root), dev_study=str(dev_study), tasks=sel, episodes=eps,
                          policy_files=len(s.manifest["policy_sha256"]),
                          dev_attempts=s.manifest["development_attempt_count"])))


if __name__ == "__main__":
    main()
