# COMPASS2 Demo-Only (`robomme-std-t1-v1`) on RoboMME Original

25 official train H5 demonstrations per task (`Yinpei/robomme-25-demos`), 0 simulator rollouts, $0 evaluation API cost, 749/800 (93.62%) on official `test`.

This branch packages the 16 frozen task programs, task-agnostic meta skill (`meta/SKILL.md`), `dataset="val"`-locked base framework (`meta/base_code/`), and the official evaluation harness (`compass2_plus/eval_plus.py --backend robomme`).

## Frozen Task Programs

| Task | Tag | Commit | Entry point (in `programs/<Task>/sim/robomme/`) |
| --- | --- | --- | --- |
| BinFill | `t1-bf-final` | `69d028f248` | `plus_run.py --task BinFill` |
| ButtonUnmask | `t1-bu-final` | `e1eb48057f` | `plus_run.py --task ButtonUnmask` |
| ButtonUnmaskSwap | `t1-bus-final` | `0642c679c6` | `plus_run.py --task ButtonUnmaskSwap` |
| InsertPeg | `t1-ip-final` | `54e106b495` | `plus_run.py --task InsertPeg` |
| MoveCube | `t1-mc-final` | `676e798ed7` | `plus_run.py --task MoveCube` |
| PatternLock | `t1-pl-final` | `77cff723b2` | `plus_run.py --task PatternLock` |
| PickHighlight | `t1-ph-final` | `c1636aa3cf` | `plus_run.py --task PickHighlight` |
| PickXtimes | `t1-px-final` | `26546be261` | `plus_run.py --task PickXtimes` |
| RouteStick | `t1-rs-final` | `5de462fc82` | `plus_run.py --task RouteStick` |
| StopCube | `t1-sc-final` | `edaf8a9902` | `plus_run.py --task StopCube` |
| SwingXtimes | `t1-sx-final` | `0011ce0439` | `plus_run.py --task SwingXtimes` |
| VideoPlaceButton | `t1-vpb-final` | `4829732a4d` | `plus_run.py --task VideoPlaceButton` |
| VideoPlaceOrder | `t1-vpo-final` | `58c56c98af` | `plus_run.py --task VideoPlaceOrder` |
| VideoRepick | `t1-vr-final` | `d800ea440b` | `plus_run.py --task VideoRepick` |
| VideoUnmask | `t1-vu-final` | `8ff3e437cd` | `plus_run.py --task VideoUnmask` |
| VideoUnmaskSwap | `t1-vus-final` | `6fc7fcae17` | `plus_run.py --task VideoUnmaskSwap` |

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
