"""Registry of the 16 RoboMME-Plus task programs in this repository (clean-r10 / dev3).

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
    name: str      # RoboMME-Plus task name
    abbr: str      # abbreviation used by the frozen code and its tags
    tag: str       # frozen tag in the development repository
    commit: str    # commit the tag points to
    runner: str    # entry point, relative to programs/<name>/sim/robomme

    @property
    def root(self) -> Path:
        return PROGRAMS / self.name

    @property
    def simdir(self) -> Path:
        return self.root / "sim" / "robomme"


_ROWS = [
    ("BinFill", "bf", "bf-c3-final", "3a1762db739df04b9b60d3b1bbdbf1dcf1e331d6", "plus_run.py"),
    ("ButtonUnmask", "bu", "bu-c3-final", "58071ccb680eca2a53e868216e5bf4049c355e8c", "plus_run.py"),
    ("ButtonUnmaskSwap", "bus", "bus-c3-final", "26de55f8f488627a73ce5867d6f1d2ad03759fef", "plus_run.py"),
    ("InsertPeg", "ip", "ip-c3-final", "5add3d9060b6ab8f9a83095a7f8eee4e04abe593", "plus_run.py"),
    ("MoveCube", "mc", "mc-c3-final", "513a6874679da049ece24f2a29fd1b1dee2c620b", "plus_run.py"),
    ("PatternLock", "pl", "pl-c3-final", "d31b2a0e1488d274a079986586681db966d309f7", "plus_run.py"),
    ("PickHighlight", "ph", "ph-c3-final", "0b8e32b988e8cd98989c6886dd296e44709aea1f", "plus_run.py"),
    ("PickXtimes", "px", "px-c3-final", "545c789237fa73aec99b018360e0137bfa263c72", "plus_run.py"),
    ("RouteStick", "rs", "rs-c3-final", "4fa00a5d59a343876b85a729f21de5b312adbe5a", "plus_run.py"),
    ("StopCube", "sc", "sc-c3-final", "1e60a4ce1c05691b4d4d2cb460056d610a08a0a0", "plus_run.py"),
    ("SwingXtimes", "sx", "sx-c3-final", "1f76bb0ae4983498ac8597ab3b6767039500f8df", "plus_run.py"),
    ("VideoPlaceButton", "vpb", "vpb-c3-final", "e10fd66982731c3dbaa4fcf1ce314c6311139726", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "vpo-c3-final", "14d10e893f89ca5f93dc466bb7d268833e6eee67", "plus_run.py"),
    ("VideoRepick", "vr", "vr-c3-final", "39947d1b0b68664d46ceab815280d1cb4f317af9", "plus_run.py"),
    ("VideoUnmask", "vu", "vu-c3-final", "aa64a90fbe1586d6e26c8ae43d792606b41dcfad", "plus_run.py"),
    ("VideoUnmaskSwap", "vus", "vus-c3-final", "07455d1590b5366435375968829113ebe035834b", "plus_run.py"),
]

TASKS = {name: Task(name, abbr, tag, commit, runner) for name, abbr, tag, commit, runner in _ROWS}
BY_ABBR = {t.abbr: t for t in TASKS.values()}


def get(name: str) -> Task:
    """Look a task up by its Plus name (any case) or its abbreviation."""
    if name in TASKS:
        return TASKS[name]
    low = {k.lower(): v for k, v in TASKS.items()}
    if name.lower() in low:
        return low[name.lower()]
    if name.lower() in BY_ABBR:
        return BY_ABBR[name.lower()]
    raise KeyError(f"unknown task {name!r}; known: {', '.join(TASKS)}")
