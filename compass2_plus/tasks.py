"""Registry of the 16 RoboMME Original task programs in this repository (robomme-std-t2-v3-val).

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
    ("BinFill", "bf", "t2-bf-final", "ec3601b49e737c34e3611a411eaa26e1e644c28f", "plus_run.py"),
    ("ButtonUnmask", "bu", "t2-bu-final", "746433c95cb5b3ec0c657503cf1dbc80a75263dd", "plus_run.py"),
    ("ButtonUnmaskSwap", "bus", "t2-bus-final", "654e77eeff95f293513e99e263ce01d10fce376d", "plus_run.py"),
    ("InsertPeg", "ip", "t2-ip-final", "df9d368ac37de11ea21565062daf04848afac8e7", "plus_run.py"),
    ("MoveCube", "mc", "t2-mc-final", "cef3c3f74564315faf9e4a95de3b87f8f8f541e2", "plus_run.py"),
    ("PatternLock", "pl", "t2-pl-final", "3bb8076418a02cc41b56df4364b5c7722bd8e65f", "plus_run.py"),
    ("PickHighlight", "ph", "t2-ph-final", "e8b5a1bf615322f760baa7225bcd971c826043e4", "plus_run.py"),
    ("PickXtimes", "px", "t2-px-final", "58a085049bb76eda233fb8d16b108e588240cb38", "plus_run.py"),
    ("RouteStick", "rs", "t2-rs-final", "7633ffc8991cbf57bb4c44c95c933af30f528ab5", "plus_run.py"),
    ("StopCube", "sc", "t2-sc-final", "22e7296a7697f55f7ff3c5bd4db4b4810f67acff", "plus_run.py"),
    ("SwingXtimes", "sx", "t2-sx-final", "0edb848fb71d7b0aae488c94bfce535dae272ac3", "plus_run.py"),
    ("VideoPlaceButton", "vpb", "t2-vpb-final", "869996057ba83accde99ea155055b077ed2d5097", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "t2-vpo-final", "42b76779cf695c9594807d6322cd3ee01b30d3bd", "plus_run.py"),
    ("VideoRepick", "vr", "t2-vr-final", "e2eaeec3b66fe661947106d2f70864fcd5168e48", "plus_run.py"),
    ("VideoUnmask", "vu", "t2-vu-final", "249df6ebe9a0a097a2971afba08d44dcc2897d38", "plus_run.py"),
    ("VideoUnmaskSwap", "vus", "t2-vus-final", "f358f05cb46773e83af3024eb6c05a350afc295d", "plus_run.py"),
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
