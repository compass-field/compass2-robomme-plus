"""Registry of the 16 RoboMME-Plus task programs in this repository (compass2-high / dev5).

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
    ("BinFill", "bf", "bf-c5-final", "4e28468e1a61faf2c73fc0dadfc063214574a0c0", "plus_run.py"),
    ("ButtonUnmask", "bu", "bu-c5-final", "55814c8afaa66b3cf7732ee81009f8ad9ed38904", "plus_run.py"),
    ("ButtonUnmaskSwap", "bus", "bus-c5-final", "ed77f0f446a7aa85a0b5b3490bb6047a2fc95dad", "plus_run.py"),
    ("InsertPeg", "ip", "ip-c5-final", "b17e45d9c1bf05432ae7906644be3441e122ce12", "plus_run.py"),
    ("MoveCube", "mc", "mc-c5-final", "47e11a939e31ffe95f3a1b6bdd0609db9cc6960f", "plus_run.py"),
    ("PatternLock", "pl", "pl-c5-final", "858fe29f4cf4a361a225ecb63cf5050f72b49ae6", "plus_run.py"),
    ("PickHighlight", "ph", "ph-c5-final", "57d51dd6ae6ab5c5b4117fb8f018ac3e4e6106f8", "plus_run.py"),
    ("PickXtimes", "px", "px-c5-final", "f323e118034765da02901a35524586139fbcf0f0", "plus_run.py"),
    ("RouteStick", "rs", "rs-c5-final", "e55f6685c3cfe5326525949223ae3992a2024fe6", "plus_run.py"),
    ("StopCube", "sc", "sc-c5-final", "d923557db64a5a638bd9910df7aa2ede07a6010a", "plus_run.py"),
    ("SwingXtimes", "sx", "sx-c5-final", "69848a9be211894a407ac8794ec67ba324f6e90b", "plus_run.py"),
    ("VideoPlaceButton", "vpb", "vpb-c5-final", "9116427c6c156f6b2dba81ce14a75c3f03038a27", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "vpo-c5-final", "5973a1b2efcb6752f8bd6767a46e9d36d4a4ef52", "plus_run.py"),
    ("VideoRepick", "vr", "vr-c5-final", "05b87717443af338dca82829b374ea91a1df1d82", "plus_run.py"),
    ("VideoUnmask", "vu", "vu-c5-final", "3bd732672ef9cc8bd5b27d31d50c6e6a0403b003", "plus_run.py"),
    ("VideoUnmaskSwap", "vus", "vus-c5-final", "dace79b4f12e7160d549d664124fd7eba1889d05", "plus_run.py"),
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
