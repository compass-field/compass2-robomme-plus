"""Registry of the 16 RoboMME Original task programs in this repository (robomme-std-t1-demo-only).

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
    ("BinFill", "bf", "t1-bf-final", "69d028f24896c49438572677ae40459fb4bfd275", "plus_run.py"),
    ("ButtonUnmask", "bu", "t1-bu-final", "e1eb48057f39727a57a2ab23e2ad8fd5c090072e", "plus_run.py"),
    ("ButtonUnmaskSwap", "bus", "t1-bus-final", "0642c679c650825c0f112d081bd645c01268a29b", "plus_run.py"),
    ("InsertPeg", "ip", "t1-ip-final", "54e106b495f0b763da2cf4ad1c4a081ddec04308", "plus_run.py"),
    ("MoveCube", "mc", "t1-mc-final", "676e798ed70810892ec111235b7ab2fa31233b2f", "plus_run.py"),
    ("PatternLock", "pl", "t1-pl-final", "77cff723b2f3f11212b561f379a6e91bb6b60545", "plus_run.py"),
    ("PickHighlight", "ph", "t1-ph-final", "c1636aa3cff6f66c9ffdd28fb1857485c5bb8fd7", "plus_run.py"),
    ("PickXtimes", "px", "t1-px-final", "26546be2613d296cc278c49628c07e0d86827e98", "plus_run.py"),
    ("RouteStick", "rs", "t1-rs-final", "5de462fc82227dd14b25a07b700b8cb938447319", "plus_run.py"),
    ("StopCube", "sc", "t1-sc-final", "edaf8a9902be0d36e24aa804ab498b148c72ef8b", "plus_run.py"),
    ("SwingXtimes", "sx", "t1-sx-final", "0011ce043972ef9806956b31f0bce80987ad0c60", "plus_run.py"),
    ("VideoPlaceButton", "vpb", "t1-vpb-final", "4829732a4d5f1764196aa823bbeae606a56927dd", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "t1-vpo-final", "58c56c98afc7f70732c5830ceadb3b8dcd9f382c", "plus_run.py"),
    ("VideoRepick", "vr", "t1-vr-final", "d800ea440bf4e342de1c24e9768d9b0ac960447f", "plus_run.py"),
    ("VideoUnmask", "vu", "t1-vu-final", "8ff3e437cd5472cd56854111644c14feaaf48b27", "plus_run.py"),
    ("VideoUnmaskSwap", "vus", "t1-vus-final", "6fc7fcae1794535737d05f6afa0696ba6851669a", "plus_run.py"),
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
