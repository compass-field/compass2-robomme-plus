"""Registry of the 16 RoboMME-Plus task programs in this repository.

Each program is the complete tree of one frozen COMPASS2 tag, vendored byte-exact
under ``programs/<Task>/``. ``tree`` is the git tree id of that tag; the copy in this
repository must hash to the same id (see ``tools/verify_programs.py``).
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
    ("BinFill", "bf", "bf-plus-v2", "2b712e27d7092c7c3bcbcf0e02dcfa289e8ba8aa", "plus_run_bf.py"),
    ("ButtonUnmask", "bu", "bu-plus-final", "9c1f334c096932f4bd9c0df059329141551540c0", "plus_run_bu.py"),
    ("ButtonUnmaskSwap", "bus", "bus-plus-final", "79e38d110996fb41c30289d8d9420e8943592ed4", "plus_run_bus.py"),
    ("InsertPeg", "ip", "ip-plus-v2", "bcc0e1d2920dc90965419c4a4f4ca8412be97f2e", "plus_run_ip.py"),
    ("MoveCube", "mc", "mc-plus-final", "c8756cc68f53f3664a16037a7f6ea920a23b47ea", "plus_run_mc.py"),
    ("PatternLock", "pl", "pl-plus-final", "4fe832d7c6ee538439cf9b094338ad8ce214197e", "plus_run_pl.py"),
    ("PickHighlight", "ph", "ph-plus-final", "3350b5464d5444ebc6a45beff5fab2636c669c35", "plus_run_ph.py"),
    ("PickXtimes", "px", "px-plus-final", "08e17c844161b2fb037a085f41a4c2ee61ab26f4", "plus_run_px.py"),
    ("RouteStick", "rs", "rs-plus-final", "7a6fd582b308ddc52d6d8db3f60ca5d1146a75e4", "plus_run_rs.py"),
    ("StopCube", "sc", "sc-plus-final", "921b36a8c61f54a6222dbd79524aa0caab46e2b3", "plus_run_sc.py"),
    ("SwingXtimes", "sx", "sx-plus-final", "d1b12c88558fbbb256b88b113b0e01f83591407e", "plus_run_sx.py"),
    # VideoPlaceButton was the first Plus task; its entry point kept the generic name.
    ("VideoPlaceButton", "vpb", "vpb-plus-v3", "e736e8bd23de3c174640868462a1ba12021aee09", "plus_run.py"),
    ("VideoPlaceOrder", "vpo", "vpo-plus-final", "428ef6acede911af7c6fde01162a6843da380a3c", "plus_run_vpo.py"),
    ("VideoRepick", "vr", "vr-plus-v3", "9d5fe0050406f62bddd8a3df4ebe860423a69eb8", "plus_run_vr.py"),
    ("VideoUnmask", "vu", "vu-plus-v3", "6179d030de99664c023fb2e0cd78b17eff89dc7e", "plus_run_vu.py"),
    ("VideoUnmaskSwap", "vus", "vus-plus-v3", "9ff9cba3759b50713f6bc2cdbc26789279e7308e", "plus_run_vus.py"),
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
