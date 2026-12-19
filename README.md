# COMPASS2-v3 (`robomme-std-t2-v1`) on RoboMME Original

25 official train H5 demonstrations per task + `dataset="val"` rollouts (zero `test` exposure), frugal VLM ($0 evaluation API cost), 797/800 (99.63%) on official `test`.

This branch packages the 16 frozen task programs, task-agnostic meta skill (`meta/SKILL.md`), `dataset="val"`-locked base framework (`meta/base_code/`), and the official evaluation harness (`compass2_plus/eval_plus.py --backend robomme`).

## Frozen Task Programs

| Task | Tag | Commit | Entry point (in `programs/<Task>/sim/robomme/`) |
| --- | --- | --- | --- |
| BinFill | `t2-bf-final` | `ec3601b49e` | `plus_run.py --task BinFill` |
| ButtonUnmask | `t2-bu-final` | `746433c95c` | `plus_run.py --task ButtonUnmask` |
| ButtonUnmaskSwap | `t2-bus-final` | `654e77eeff` | `plus_run.py --task ButtonUnmaskSwap` |
| InsertPeg | `t2-ip-final` | `df9d368ac3` | `plus_run.py --task InsertPeg` |
| MoveCube | `t2-mc-final` | `cef3c3f745` | `plus_run.py --task MoveCube` |
| PatternLock | `t2-pl-final` | `3bb8076418` | `plus_run.py --task PatternLock` |
| PickHighlight | `t2-ph-final` | `e8b5a1bf61` | `plus_run.py --task PickHighlight` |
| PickXtimes | `t2-px-final` | `58a085049b` | `plus_run.py --task PickXtimes` |
| RouteStick | `t2-rs-final` | `7633ffc899` | `plus_run.py --task RouteStick` |
| StopCube | `t2-sc-final` | `22e7296a76` | `plus_run.py --task StopCube` |
| SwingXtimes | `t2-sx-final` | `0edb848fb7` | `plus_run.py --task SwingXtimes` |
| VideoPlaceButton | `t2-vpb-final` | `869996057b` | `plus_run.py --task VideoPlaceButton` |
| VideoPlaceOrder | `t2-vpo-final` | `42b76779cf` | `plus_run.py --task VideoPlaceOrder` |
| VideoRepick | `t2-vr-final` | `e2eaeec3b6` | `plus_run.py --task VideoRepick` |
| VideoUnmask | `t2-vu-final` | `249df6ebe9` | `plus_run.py --task VideoUnmask` |
| VideoUnmaskSwap | `t2-vus-final` | `f358f05cb4` | `plus_run.py --task VideoUnmaskSwap` |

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
