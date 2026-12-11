import sys
import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>")
from tasks import plus_geo as pg

H5_PATH = "<PLUS_DEMOS_DIR>/h5/record_dataset_MoveCube.h5"
XR = (-0.55, 0.45)
YR = (-0.55, 0.55)
CELL = 0.004


def height_at(hm, x, y, r=0.015):
    nx, ny = hm.shape
    gx = XR[0] + (np.arange(nx) + 0.5) * CELL
    gy = YR[0] + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    m = ((X - x) ** 2 + (Y - y) ** 2 <= r ** 2) & np.isfinite(hm)
    if not m.any():
        return np.nan
    return float(np.nanmax(hm[m]))


def inspect_ramp_and_drop(ep, t0, t_open, label):
    fr_f = pg.frame_from_h5(ep[f"timestep_{t0}"], "front", step=t0)
    fr_w = pg.frame_from_h5(ep[f"timestep_{t0}"], "wrist", step=t0)
    sc_f = pg.detect(fr_f, x_range=XR, y_range=YR, drop=("fragment",))
    sc = pg.detect_views([fr_f, fr_w], x_range=XR, y_range=YR, drop=("fragment",))
    ramp = max([o for o in sc.objects if o.area > 0.012 or o.length > 0.12], key=lambda o: o.area, default=None)
    red = min([o for o in sc.objects if o.colour["name"] == "red" and o.length < 0.09], key=lambda o: o.area, default=None)
    purp = min([o for o in sc.objects if o.colour["name"] == "purple" and o.length < 0.09], key=lambda o: o.area, default=None)
    eef_open = np.array(ep[f"timestep_{t_open}/obs/eef_state"][()], dtype=float)
    hm = sc_f.heightmap
    z_ramp_under_drop = height_at(hm, eef_open[0], eef_open[1], r=0.025)
    nx, ny = hm.shape
    gx = XR[0] + (np.arange(nx) + 0.5) * CELL
    gy = YR[0] + (np.arange(ny) + 0.5) * CELL
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    rxy = np.array(ramp.xy)
    rmask = np.isfinite(hm) & (hm > 0.015) & ((X - rxy[0]) ** 2 + (Y - rxy[1]) ** 2 < (ramp.length * 0.7) ** 2)
    zs, xs, ys = hm[rmask], X[rmask], Y[rmask]
    hi = zs > np.percentile(zs, 85)
    lo = zs < np.percentile(zs, 25)
    hi_xy = np.array([xs[hi].mean(), ys[hi].mean()])
    lo_xy = np.array([xs[lo].mean(), ys[lo].mean()])
    print(f"  BALL {label}: ramp_xy={rxy.round(3).tolist()} top={ramp.top:.3f} hi_xy={hi_xy.round(3).tolist()} lo_xy={lo_xy.round(3).tolist()}")
    print(f"    cube={np.round(red.xy,3).tolist()} purp={np.round(purp.xy,3).tolist()}")
    print(f"    drop_eef={eef_open[:3].round(4).tolist()} z_ramp_at_drop={z_ramp_under_drop:.4f} clearance={eef_open[2]-z_ramp_under_drop:.4f}")


def inspect_cue(ep, t0, t_close, t_end, label):
    fr_f = pg.frame_from_h5(ep[f"timestep_{t0}"], "front", step=t0)
    fr_w = pg.frame_from_h5(ep[f"timestep_{t0}"], "wrist", step=t0)
    sc = pg.detect_views([fr_f, fr_w], x_range=XR, y_range=YR, drop=("fragment",))
    eef_c = np.array(ep[f"timestep_{t_close}/obs/eef_state"][()], dtype=float)
    red = min([o for o in sc.objects if o.colour["name"] == "red" and o.length < 0.09], key=lambda o: o.area, default=None)
    purp = min([o for o in sc.objects if o.colour["name"] == "purple" and o.length < 0.09], key=lambda o: o.area, default=None)
    rxy, pxy = np.array(red.xy), np.array(purp.xy)
    ts = list(range(t_close, t_end + 1))
    eefs = np.array([ep[f"timestep_{t}/obs/eef_state"][()] for t in ts], dtype=float)
    dps = np.linalg.norm(np.diff(eefs[:, :3], axis=0), axis=1)
    i_fast = int(np.argmax(dps))
    i0 = max(0, i_fast - 5)
    while i0 > 0 and dps[i0] > 0.003:
        i0 -= 1
    i1 = min(len(ts) - 1, i_fast + 5)
    while i1 < len(dps) - 1 and dps[i1] > 0.003:
        i1 += 1
    p_pre, p_post = eefs[i0], eefs[i1]
    thrust = p_post[:2] - p_pre[:2]
    ct = pxy - rxy
    dc, sc_ = np.cos(eef_c[5]), np.sin(eef_c[5])
    dp_, sp = np.cos(p_pre[5]), np.sin(p_pre[5])
    Rc = np.array([[dc, -sc_], [sc_, dc]])
    Rp = np.array([[dp_, -sp], [sp, dp_]])
    v_local = np.linalg.solve(Rp - Rc, eef_c[:2] - p_pre[:2])
    pivot = eef_c[:2] + Rc @ v_local
    print(f"  CUE {label}: close_eef={eef_c[:3].round(4).tolist()} yaw_c={eef_c[5]:.3f}")
    print(f"    pre_thrust t={ts[i0]} p={p_pre[:3].round(4).tolist()} yaw={p_pre[5]:.3f}")
    print(f"    post_thrust t={ts[i1]} p={p_post[:3].round(4).tolist()} yaw={p_post[5]:.3f} thrust_len={np.linalg.norm(thrust):.4f} max_dp={dps.max():.4f}")
    print(f"    thrust_ang={np.rad2deg(np.arctan2(thrust[1], thrust[0])):.1f} deg | cube->targ_ang={np.rad2deg(np.arctan2(ct[1], ct[0])):.1f} deg")
    print(f"    cube={rxy.round(3).tolist()} purp={pxy.round(3).tolist()} dist(pre, cube)={np.linalg.norm(p_pre[:2]-rxy):.3f} dist(post, cube)={np.linalg.norm(p_post[:2]-rxy):.3f}")
    print(f"    inferred local pivot={v_local.round(4).tolist()} world_pivot={pivot.round(4).tolist()} dist_pivot_to_cube={np.linalg.norm(pivot-rxy):.3f}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        inspect_ramp_and_drop(f["episode_3"], 0, 294, "VID")
        inspect_ramp_and_drop(f["episode_3"], 406, 747, "EXE")
        inspect_cue(f["episode_4"], 0, 101, 331, "VID")
        inspect_cue(f["episode_4"], 332, 488, 686, "EXE")


if __name__ == "__main__":
    main()
