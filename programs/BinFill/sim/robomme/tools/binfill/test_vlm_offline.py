"""M4 Mandatory Offline VLM Prompt Validation for BinFill (runs against local broker, 0 Plus starts)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import answer_sheet as asr
from tasks import binfill_perception as bp
from tasks import registry  # noqa: F401
from tasks import binfill_plus as bf
from tasks import plus_geo as pg


def main():
    os.environ.setdefault("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
    os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")
    os.environ.setdefault("COMPILE_MODEL", "gpt-6.1-sol")

    h5_path = Path("<DEV_ROOT>/bf/demos/h5/record_dataset_BinFill.h5")
    out_dir = Path("<DEV_ROOT>/bf/work/ana/vlm_offline")
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = asr.AnswerSheet(effort="high", max_calls=8, max_seconds=420, timeout=110, retries=0,
                            cache_dir=out_dir / "cache", log=print)

    with h5py.File(h5_path, "r") as f:
        # Test 1: Reset fixture identification (Bin & Button) on ep 2 (hard conveyor) under heavy warm tint
        fr2 = pg.frame_from_h5(f["episode_2"]["timestep_0"], "front", 0)
        tinted = np.clip(fr2.rgb.astype(np.float32) * np.array([1.3, 0.85, 0.45]), 0, 255).astype(np.uint8)
        sc2 = pg.detect(fr2)
        cands = [ob for ob in sc2.objects if float(ob.area * 1e4) < 300.0]
        t0 = time.time()
        ans_bin = sheet.ask(
            "Which numbered object is the hollow square BIN (box with a dark square hole to drop cubes into)? Return its single ID.",
            candidates=cands, current=tinted, keys=[], hint="", n_answers=1, blends=0, crops=0,
        )
        print(f"[Test 1a - Bin ID under warm tint] ok={ans_bin.ok} ids={ans_bin.ids} ({time.time()-t0:.1f}s) reason={ans_bin.reason}")
        # Ground truth in ep2 t=0: id=2 is bin [-0.257, -0.017], id=1 is button [-0.388, 0.317]
        t0 = time.time()
        ans_btn = sheet.ask(
            "Which numbered object is the push BUTTON (small square base with a raised round cap to press to stop)? Return its single ID.",
            candidates=cands, current=tinted, keys=[], hint="", n_answers=1, blends=0, crops=0,
        )
        print(f"[Test 1b - Button ID under warm tint] ok={ans_btn.ok} ids={ans_btn.ids} ({time.time()-t0:.1f}s) reason={ans_btn.reason}")

        # Test 2: Held-cube color check on ep 0 (dim light, red cube at t=94) and ep 2 (conveyor, green cube at t=412) under warm tint
        w_ep0_red = np.asarray(f["episode_0"]["timestep_94"]["obs/wrist_rgb"][()])
        t0 = time.time()
        ok1, a1, _ = bf._broker_json_call(
            "You are inspecting a robot's top-down wrist camera right after grasping a cube. "
            "The grasped cube appears at the bottom-center directly between the two grey gripper fingers. "
            "Lighting is dim; use the grey robot fingers as neutral reference. "
            "What is the true color of the held cube?",
            {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "white", "black", "grey", "none"]}, "confidence": {"type": "string", "enum": ["high", "medium", "low"]}, "reason": {"type": "string"}}, "required": ["color", "confidence", "reason"], "additionalProperties": False},
            [("wrist_red.png", bf._rgb_to_png_bytes(w_ep0_red, scale=2))], print, effort="high", timeout=100, req_id="test2a",
        )
        print(f"[Test 2a - Held cube ep0 dim red] ok={ok1} ans={a1} ({time.time()-t0:.1f}s)")

        w_ep2_grn = np.asarray(f["episode_2"]["timestep_412"]["obs/wrist_rgb"][()])
        w_ep2_grn_tint = np.clip(w_ep2_grn.astype(np.float32) * np.array([1.35, 0.72, 0.35]), 0, 255).astype(np.uint8)
        t0 = time.time()
        ok2, a2, _ = bf._broker_json_call(
            "You are inspecting a robot's top-down wrist camera right after grasping a cube. "
            "The grasped cube appears at the bottom-center directly between the two grey gripper fingers. "
            "Lighting may be heavily color-tinted; use the grey robot fingers as a neutral color reference. "
            "What is the true color of the held cube?",
            {"type": "object", "properties": {"color": {"type": "string", "enum": ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "white", "black", "grey", "none"]}, "confidence": {"type": "string", "enum": ["high", "medium", "low"]}, "reason": {"type": "string"}}, "required": ["color", "confidence", "reason"], "additionalProperties": False},
            [("wrist_grn.png", bf._rgb_to_png_bytes(w_ep2_grn_tint, scale=2))], print, effort="high", timeout=100, req_id="test2b",
        )
        print(f"[Test 2b - Held cube ep2 tinted green] ok={ok2} ans={a2} ({time.time()-t0:.1f}s)")

        # Test 3: Cube color identification on crowded ep 1 conveyor belt (t=300) under severe warm cast
        fr1 = pg.frame_from_h5(f["episode_1"]["timestep_300"], "front", 300)
        lay1 = bp.fit_scene_layout(pg.frame_from_h5(f["episode_1"]["timestep_0"], "front", 0))
        dets1 = bp.detect_cubes(fr1, lay1)
        cands1 = [{"id": i + 1, "bbox": d.bbox, "colour": {"name": "unknown"}, "top": round(d.z_top, 3),
                   "area": round(d.area_cm2 * 1e-4, 4), "xy": [round(float(d.xy[0]), 3), round(float(d.xy[1]), 3)]}
                  for i, d in enumerate(dets1)]
        true_greens = [i + 1 for i, d in enumerate(dets1) if d.color == "green"]
        tinted1 = np.clip(fr1.rgb.astype(np.float32) * np.array([1.35, 0.72, 0.35]), 0, 255).astype(np.uint8)
        t0 = time.time()
        ans_g = sheet.ask(
            "Look closely at all numbered cubes on the conveyor belt (the image has a strong warm tint; use the grey belt as a neutral reference). "
            "Which numbered cube IDs are GREEN cubes? Return all matching IDs.",
            candidates=cands1, current=tinted1, keys=[], hint="", blends=0, crops=0,
        )
        print(f"[Test 3 - Crowded tinted conveyor GREEN IDs] true={true_greens} pred={ans_g.ids} ok={ans_g.ok} ({time.time()-t0:.1f}s) reason={ans_g.reason}")

        # Test 4: Unusual phrasing instruction parsing
        t0 = time.time()
        c_p, o_p = bf._vlm_parse_instruction("drop a pair of crimson blocks and one emerald block into the receptacle, afterwards hit the stop switch", fr2.rgb, print)
        print(f"[Test 4 - Unusual phrasing parse] counts={c_p} order={o_p} ({time.time()-t0:.1f}s)")

    print("AnswerSheet stats:", sheet.stats())


if __name__ == "__main__":
    main()
