"""Registry of the 16 RoboMME Original task programs in this repository (robomme-std-t3-v4-high-val).

Each program is the complete tree of one frozen COMPASS2 tag, vendored under
``programs/<Task>/``. ``tree`` is the git tree id in ``MANIFEST.json``; the copy in
this repository must hash to the same id (see ``tools/verify_programs.py``).
"""
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROGRAMS = REPO / "programs"
SIM_CLIENT = REPO / "harness" / "plus_sim_client"


@dataclass(frozen=True)
class Task:
    name: str
    abbr: str
    tag: str
    commit: str
    runner: str

    @property
    def root(self) -> Path:
        return PROGRAMS / self.name

    @property
    def simdir(self) -> Path:
        return self.root / "sim" / "robomme"


_ROWS = [
    ("BinFill", "bf", "t3-bf-final", "f2434f170e61a80d13bbdc7b3af2081737782a78", "plus_run.py"),
    ("ButtonUnmask", "bu", "t3-bu-final", "6a59fdc098dc6b519ca11a8c2c5da0985fd4c9e8", "plus_run.py"),
    ("ButtonUnmaskSwap", "bus", "t3-bus-final", "21081c386a1a78e92e1caa0a7d53c0cfcb2b476e", "plus_run.py"),
    ("InsertPeg", "ip", "t3-ip-final", "9a54c674a0be8f986f6c0d6b3eaeaed22d109403", "plus_run.py"),
    ("MoveCube", "mc", "t3-mc-final", "adedd54365240d388c98db7ce2adc1ca4f2db356", "plus_run.py"),
    ("PatternLock", "pl", "t3-pl-final", "e9193d0e9a35d815cc5735da178aaa0ea6195d58", "plus_run.py"),
    ("PickHighlight", "ph", "t3-ph-final", "a29562a05ba8fcbe9be4891feb43bfb0a06a590a", "plus_run.py"),
    ("PickXtimes", "px", "t3-px-final", "63f869c87367b2b3e46acaf45e803478d3501a45", "plus_run.py"),
    ("RouteStick", "rs", "t3-rs-final", "3defbe943843153060716fcd4ccb787b9684a145", "plus_run.py"),
    ("StopCube", "sc", "t3-sc-final", "cfa4ebec23c24ba0994ff240d12c3e648d2c2166", "plus_run.py"),
    ("SwingXtimes", "sx", "t3-sx-final", "544010ad1a74da34bd032a9045db9e8a293d2639", "plus_run.py"),
    ("VideoPlaceButton", "vpb", "t3-vpb-final", "a473e335a32162b13c73696e28bddcd516e56596", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "t3-vpo-final", "69da219ca660d9a8e51f157565e53dd20774d106", "plus_run.py"),
    ("VideoRepick", "vr", "t3-vr-final", "b32b8cf51923529a951da644cc9e102a6205f0cc", "plus_run.py"),
    ("VideoUnmask", "vu", "t3-vu-final", "d1baae852660fc504c23a15c2d9890b6aabfede3", "plus_run.py"),
    ("VideoUnmaskSwap", "vus", "t3-vus-final", "719ef842894a69bff134cde6de8a325789797b73", "plus_run.py"),
]

TASKS = {name: Task(name, abbr, tag, commit, runner) for name, abbr, tag, commit, runner in _ROWS}
BY_ABBR = {t.abbr: t for t in TASKS.values()}


def get(name: str) -> Task:
    """Look a task up by its RoboMME name (any case) or its abbreviation."""
    if name in TASKS:
        return TASKS[name]
    low = {k.lower(): v for k, v in TASKS.items()}
    if name.lower() in low:
        return low[name.lower()]
    if name.lower() in BY_ABBR:
        return BY_ABBR[name.lower()]
    raise KeyError(f"unknown task {name!r}; known: {', '.join(TASKS)}")
