"""Unit tests for ButtonUnmaskSwap (`bus_plus`) task logic (no simulator required)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks import plus_geo as pg
from tasks import registry
from tasks.bus_plus import (
    ContainerTracker,
    _classify_t0,
    _extract_containers,
    parse_target_colors,
)


def _geo(id_, xy, top=0.034, area=0.0013, col="red", kind="object"):
    return pg.GeoObject(
        id=id_,
        xy=np.asarray(xy, dtype=float),
        top=top,
        area=area,
        length=0.05,
        width=0.05,
        yaw=0.0,
        shape="box",
        kind=kind,
        colour={"name": col, "rgb": [128, 128, 128], "hsv": [0, 0, 0.5]},
        bbox=[0, 0, 10, 10], n_cells=10, pixel=[0.0, 0.0], n_pixels=10,
        edge=False,
    )


def test_parse_target_colors():
    g1 = "first press both buttons on the table, then pick up the container hiding the blue cube"
    assert parse_target_colors(g1) == ["blue"]
    g2 = "first press both buttons on the table, then pick up the container hiding the blue cube, finally pick up another container hiding the green cube"
    assert parse_target_colors(g2) == ["blue", "green"]
    g3 = "First press both buttons once, then pick up the container hiding the green cube, followed by the one hiding the blue cube, and finally the one hiding the red cube."
    assert parse_target_colors(g3) == ["green", "blue", "red"]
    print("ok test_parse_target_colors")


def test_classify_t0_and_sliver_filter():
    objs = [
        _geo(1, [-0.19, 0.07], top=0.033, area=0.0050, col="grey"),
        _geo(2, [-0.18, -0.10], top=0.033, area=0.0032, col="grey"),
        _geo(3, [0.02, 0.10], top=0.034, area=0.0013, col="blue"),
        _geo(4, [0.05, -0.05], top=0.034, area=0.0014, col="green"),
        _geo(5, [-0.04, 0.01], top=0.034, area=0.0013, col="yellow"),
    ]
    sc = pg.Scene(cam="front", step=0, dropped=[], plane=(0.0,0.0,0.0), plane_inliers=1.0, warnings=[], objects=objs)
    btns, cubes, high = _classify_t0(sc)
    assert len(btns) == 2 and len(cubes) == 3 and len(high) == 0

    # Test container sliver suppression near occluder
    c_objs = [
        _geo(1, [-0.19, 0.07], top=0.033, area=0.0050, col="grey"),
        _geo(2, [0.05, -0.02], top=0.072, area=0.0036, col="white"),
        _geo(3, [0.05, 0.005], top=0.072, area=0.0009, col="white"),  # partial sliver 2.5cm away
        _geo(4, [-0.04, 0.12], top=0.072, area=0.0038, col="white"),
    ]
    sc2 = pg.Scene(cam="front", step=10, dropped=[], plane=(0.0,0.0,0.0), plane_inliers=1.0, warnings=[], objects=c_objs)
    kept = _extract_containers(sc2, [np.array([-0.19, 0.07]), np.array([-0.18, -0.10])])
    assert len(kept) == 2
    print("ok test_classify_t0_and_sliver_filter")


def test_tracker_cover_and_swap():
    cubes = [
        {"color": "blue", "xy": [0.0, 0.10]},
        {"color": "green", "xy": [0.0, -0.10]},
        {"color": "red", "xy": [0.08, 0.0]},
    ]
    btns = [np.array([-0.20, 0.10]), np.array([-0.20, -0.10])]
    tr = ContainerTracker(cubes, btns, [], ["blue", "green"])
    assert not tr.covered
    c_objs = [
        _geo(1, [0.0, 0.10], top=0.072, area=0.0035, col="white"),
        _geo(2, [0.0, -0.10], top=0.072, area=0.0035, col="white"),
        _geo(3, [0.08, 0.0], top=0.072, area=0.0035, col="white"),
        _geo(4, [-0.05, -0.05], top=0.072, area=0.0035, col="white"),  # empty 4th bin
    ]
    tr._start_covered(32, c_objs)
    assert tr.covered
    assert len(tr.tracks) == 4
    b = tr.find_by_color("blue")[0]
    assert np.allclose(b["xy"], [0.0, 0.10])
    e = tr.find_by_color("empty")[0]
    assert np.allclose(e["xy"], [-0.05, -0.05])
    print("ok test_tracker_cover_and_swap")


if __name__ == "__main__":
    test_parse_target_colors()
    test_classify_t0_and_sliver_filter()
    test_tracker_cover_and_swap()
