# COMPASS2-High (`robomme-std-t3-v1`) on RoboMME Original

25 official train H5 demonstrations per task + `dataset="val"` rollouts + high-exploration hardening & proactive high-effort VLM fallback (zero `test` exposure, $0 evaluation API cost), 797/800 (99.63%) on official `test`.

This branch packages the 16 frozen task programs, task-agnostic meta skill (`meta/SKILL.md`), `dataset="val"`-locked base framework (`meta/base_code/`), and the official evaluation harness (`compass2_plus/eval_plus.py --backend robomme`).

## Frozen Task Programs

| Task | Tag | Commit | Entry point (in `programs/<Task>/sim/robomme/`) |
| --- | --- | --- | --- |
| BinFill | `t3-bf-final` | `f2434f170e` | `plus_run.py --task BinFill` |
| ButtonUnmask | `t3-bu-final` | `6a59fdc098` | `plus_run.py --task ButtonUnmask` |
| ButtonUnmaskSwap | `t3-bus-final` | `21081c386a` | `plus_run.py --task ButtonUnmaskSwap` |
| InsertPeg | `t3-ip-final` | `9a54c674a0` | `plus_run.py --task InsertPeg` |
| MoveCube | `t3-mc-final` | `adedd54365` | `plus_run.py --task MoveCube` |
| PatternLock | `t3-pl-final` | `e9193d0e9a` | `plus_run.py --task PatternLock` |
| PickHighlight | `t3-ph-final` | `a29562a05b` | `plus_run.py --task PickHighlight` |
| PickXtimes | `t3-px-final` | `63f869c873` | `plus_run.py --task PickXtimes` |
| RouteStick | `t3-rs-final` | `3defbe9438` | `plus_run.py --task RouteStick` |
| StopCube | `t3-sc-final` | `cfa4ebec23` | `plus_run.py --task StopCube` |
| SwingXtimes | `t3-sx-final` | `544010ad1a` | `plus_run.py --task SwingXtimes` |
| VideoPlaceButton | `t3-vpb-final` | `a473e335a3` | `plus_run.py --task VideoPlaceButton` |
| VideoPlaceOrder | `t3-vpo-final` | `69da219ca6` | `plus_run.py --task VideoPlaceOrder` |
| VideoRepick | `t3-vr-final` | `b32b8cf519` | `plus_run.py --task VideoRepick` |
| VideoUnmask | `t3-vu-final` | `d1baae8526` | `plus_run.py --task VideoUnmask` |
| VideoUnmaskSwap | `t3-vus-final` | `719ef84289` | `plus_run.py --task VideoUnmaskSwap` |

## Verify

```bash
python3 tools/verify_programs.py
python3 -m unittest discover -s tests -v
```

## Evaluate on Official RoboMME `test` Split

```bash
export ROBOMME_PLUS_REPO=<ROBOMME_BENCHMARK_DIR>
export ROBOMME_POLICY_REPO=<ROBOMME_POLICY_LEARNING_DIR>
export COMPASS_POLICY_SERVER=127.0.0.1:8001   # official Yinpei/pi05_baseline step 79999
python -m compass2_plus.eval_plus --backend robomme --tasks all --episodes 0-49 \
  --max-steps 1300 --out runs/robomme_test --sim-python $EVAL_PY --policy-python $EVAL_PY
```

## License

Released under the [MIT License](LICENSE).
