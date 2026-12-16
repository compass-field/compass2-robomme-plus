"""Unit tests for VideoPlaceButton perception, instruction parsing, color matching, and 2-solver swap tracking."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import vpb_perception as vp


def test_parse_instruction():
    p1 = vp.parse_instruction("watch the video carefully, then place the red cube on the target where it was first placed after the button was pressed")
    assert p1["color"] == "red" and p1["relation"] == "after" and p1["ordinal"] == 0 and p1["confident"]

    p2 = vp.parse_instruction("watch the video carefully, then place the blue cube on the target right before the button was pressed")
    assert p2["color"] == "blue" and p2["relation"] == "before" and p2["ordinal"] == -1 and p2["confident"]

    p3 = vp.parse_instruction("place the green cube on the target where it was second placed after the button was pressed")
    assert p3["color"] == "green" and p3["relation"] == "after" and p3["ordinal"] == 1 and p3["confident"]

    p4 = vp.parse_instruction("do something ambiguous with the cube")
    assert not p4["confident"]


def test_color_matching_lighting():
    # Under extreme dim (0.35x) and bright (1.65x), normalized chromaticity + hue still separates R/G/B cleanly
    base = [
        {"top_rgb": np.array([230.0, 10.0, 10.0]), "wb_rgb": np.array([230.0, 10.0, 10.0]), "colour_name": "red"},
        {"top_rgb": np.array([10.0, 230.0, 10.0]), "wb_rgb": np.array([10.0, 230.0, 10.0]), "colour_name": "green"},
        {"top_rgb": np.array([10.0, 10.0, 230.0]), "wb_rgb": np.array([10.0, 10.0, 230.0]), "colour_name": "blue"},
    ]
    for scale in (0.35, 1.0, 1.65):
        cubes = [
            {"top_rgb": np.clip(c["top_rgb"] * scale, 0, 255), "wb_rgb": c["wb_rgb"], "colour_name": c["colour_name"]}
            for c in base
        ]
        for idx, col in enumerate(("red", "green", "blue")):
            m = vp.match_cube_color(cubes, col, lighting_anomalous=(scale != 1.0))
            assert m["idx"] == idx, f"scale={scale} col={col} got {m}"


def test_two_lane_4slot_and_6slot_matching():
    slots = np.array([
        [-0.30, -0.25],
        [-0.25, +0.20],
        [-0.10, -0.15],
        [-0.08, +0.18],
        [+0.05, -0.22],
        [+0.08, +0.25],
    ])
    # Simulate a 4-slot simultaneous swap: (0<->3) with lane=+0.11, (1<->4) with lane=-0.09 at 4x subsampling!
    times = np.arange(0, 44, 4)
    r = np.clip((times - 2.0) / 38.0, 0.0, 1.0)
    s = 0.5 * (1.0 - np.cos(np.pi * r))
    arc = np.sin(np.pi * s)

    def _pair_pts(a, b, ell):
        pA, pB = slots[a], slots[b]
        d = pB - pA
        u = d / (np.linalg.norm(d) + 1e-9)
        n = np.array([-u[1], u[0]])
        return (
            (1 - s[:, None]) * pA + s[:, None] * pB + (ell * arc)[:, None] * n,
            (1 - s[:, None]) * pB + s[:, None] * pA - (ell * arc)[:, None] * n,
        )

    ab1, ba1 = _pair_pts(0, 3, 0.11)
    ab2, ba2 = _pair_pts(1, 4, -0.09)
    blobs = [[ab1[k], ba1[k], ab2[k], ba2[k]] for k in range(len(times))]

    scored = []
    for m in vp._perfect_matchings([0, 1, 3, 4]):
        cost, _ = vp._score_two_lane_matching(m, slots, blobs, times)
        scored.append((cost, m))
    scored.sort(key=lambda x: x[0])
    best_pairs = {tuple(sorted(p)) for p in scored[0][1]}
    assert best_pairs == {(0, 3), (1, 4)}, f"Expected {{(0,3),(1,4)}}, got {scored}"
    assert scored[1][0] - scored[0][0] > 0.025, f"Margin too small: {scored}"

    # Also test CV tracker on a synthetic 3-cycle: 0 -> 2 -> 5 -> 0!
    blobs3 = []
    for k in range(len(times)):
        p0 = (1 - s[k]) * slots[0] + s[k] * slots[2]
        p2 = (1 - s[k]) * slots[2] + s[k] * slots[5]
        p5 = (1 - s[k]) * slots[5] + s[k] * slots[0]
        blobs3.append([p0, p2, p5])
    perm3, err3 = vp._solve_general_cv_tracker([0, 2, 5], slots, blobs3, times)
    assert perm3 == {0: 2, 2: 5, 5: 0}, f"3-cycle failed: {perm3} (err={err3})"


if __name__ == "__main__":
    test_parse_instruction()
    test_color_matching_lighting()
    test_two_lane_4slot_and_6slot_matching()
    print("ALL VPB UNIT TESTS PASSED")
