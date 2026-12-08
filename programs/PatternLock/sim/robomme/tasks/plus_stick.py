"""Stick tool of the RoboMME stick tasks (PatternLock, RouteStick) on RoboMME-Plus: kinematics and run-time
measurement of the stick from the front camera.

Plus mounts the stick at an angle that changes per episode (demos: 0 / 13.7 / 29.4 deg) and the drawing must keep the
stick near vertical. The packets report the native TCP (`eef_state`) = FK of `panda_hand_tcp` of the ManiSkill
panda_stick model (0.15 m below `panda_hand` on its z axis; work/ana/fk1.py: identical to 0.0 mm on all three
demos), which is the stick tip only when the stick is straight. The real tip is therefore measured at run time:

  tip_h     the stick tip in the hand frame (`panda_hand`), from the front depth while the stick is in view
            (`measure_tip`): the points of the stick below the hand body, the far end from the stick's mount point,
            corrected for the visible-surface offset of a 8 mm cylinder (calibrated on the original simulator, where
            the TCP is the tip, and checked on the Plus demos);
  direction from the mount point MOUNT_H (the top of the stick cylinder in the panda_stick model; the Plus demos'
            tips lie on lines through it, work/ana/fk2.py) to tip_h;
  vertical  the hand orientation that turns that direction straight down with the smallest rotation from the
            current orientation (`vertical_rotation`), as the Plus expert does (hand tilted by the stick angle).

Only observations and the robot model are used (front depth, its extrinsic, joint angles). No simulator state.
"""
from __future__ import annotations

import os

import numpy as np

BASE_POSE = np.array([-0.615, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])      # robot base (x, y, z, qw, qx, qy, qz), world frame
TCP_H = np.array([0.0, 0.0, 0.15])     # native TCP in the hand frame (panda_stick.urdf panda_hand_tcp_joint)
MOUNT_H = np.array([0.0, 0.0, 0.05])   # top of the stick cylinder in the hand frame (panda_stick.urdf: z 0.05-0.15)
STICK_R = 0.008                        # stick radius (panda_stick.urdf)
HAND_BODY_Z = 0.068                    # hand-frame z below which the hand body fills the view (front depth histograms)
FAR_BAND = 0.005                       # m: points this close to the farthest stick point form the far end
SURF_SHIFT = 0.0068                    # m: far-end centroid -> axis, away from the camera (calibrated, see measure_tip)
AXIAL_SHIFT = 0.0025                   # m: far-end centroid -> tip along the stick (calibrated)
STRAIGHT_TOL = 0.004                   # m: a measured tip this close to the native TCP is the straight stick (tip = TCP)

STICK_LINKS = ['panda_link0', 'panda_link1', 'panda_link2', 'panda_link3', 'panda_link4', 'panda_link5', 'panda_link6',
               'panda_link7', 'panda_link8', 'panda_hand', 'panda_hand_tcp', 'camera_base_link', 'camera_link']
STICK_JOINTS = ['panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4', 'panda_joint5', 'panda_joint6',
                'panda_joint7']


# ---------------------------------------------------------------------------------------------------------------
# rotations (quaternions w, x, y, z)
def quat_to_R(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def axis_angle_R(axis, angle):
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rot_angle(Ra, Rb):
    """Angle (rad) of the rotation between two orientations."""
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1) / 2
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


# ---------------------------------------------------------------------------------------------------------------
class StickKinematics:
    """FK / IK of the panda_stick model without a simulator object (same interface as runtime.Kinematics).

    `fk` / `ik` work on the native TCP (`eef_state`), as the runtime expects; `hand_pose` gives `panda_hand`.
    """

    def __init__(self):
        import mani_skill
        import mplib
        urdf = os.path.join(os.path.dirname(mani_skill.__file__), "assets", "robots", "panda", "panda_stick.urdf")
        self.pl = mplib.Planner(urdf=urdf, srdf=urdf.replace(".urdf", ".srdf"), user_link_names=STICK_LINKS,
                                user_joint_names=STICK_JOINTS, move_group="panda_hand_tcp")
        self.pl.set_base_pose(BASE_POSE.copy())
        self.model = self.pl.pinocchio_model
        self.link = self.pl.move_group_link_id
        self.hand_link = STICK_LINKS.index("panda_hand")
        self.base_p, self.base_q = BASE_POSE[:3].copy(), BASE_POSE[3:].copy()
        self.offset = np.zeros(3)

    @staticmethod
    def _rot(q):
        return quat_to_R(q)

    def _fk_link(self, q7, link):
        self.model.compute_forward_kinematics(np.asarray(q7, dtype=np.float64)[:7])
        pose = np.asarray(self.model.get_link_pose(link))
        return quat_to_R(self.base_q) @ pose[:3] + self.base_p, pose[3:]

    def fk_pose(self, q7):
        """Native TCP position (world) and orientation quaternion (base frame = world: identity base rotation)."""
        return self._fk_link(q7, self.link)

    def fk(self, q7):
        return self.fk_pose(q7)[0] + self.offset

    def hand_pose(self, q7):
        """`panda_hand` position (world) and rotation matrix (world)."""
        p, q = self._fk_link(q7, self.hand_link)
        return p, quat_to_R(q)

    def calibrate(self, q7, measured_p):
        self.offset = np.zeros(3)
        self.offset = np.asarray(measured_p) - self.fk(q7)
        return self.offset

    def ik(self, p_world, quat_base, seed_q7):
        target = np.asarray(p_world) - self.offset
        goal = np.concatenate([quat_to_R(self.base_q).T @ (target - self.base_p), quat_base])
        seed = np.asarray(seed_q7, dtype=np.float64)[:7]
        try:
            status, sols = self.pl.IK(goal, seed)
        except Exception:
            return None
        if status != "Success" or len(sols) == 0:
            return None
        return np.asarray(min(sols, key=lambda s: np.max(np.abs(np.asarray(s[:7]) - seed)))[:7])


# ---------------------------------------------------------------------------------------------------------------
def camera_centre(extrinsic):
    """World position of a camera from its world-to-camera extrinsic (3x4)."""
    E = np.asarray(extrinsic, dtype=float)
    return -E[:, :3].T @ E[:, 3]


def stick_points(world, hand_p, hand_R, table_z=0.0):
    """Front-depth points of the stick in the hand frame: below the hand body, within reach of the mount point,
    above the table and the disks.

    Args:
        world: Back-projected front depth (H, W, 3), metres.
        hand_p, hand_R: `panda_hand` pose (world).

    Returns:
        (N, 3) hand-frame points.
    """
    P = np.asarray(world, dtype=float).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    P = P[P[:, 2] > table_z + 0.028]
    X = (P - hand_p) @ hand_R
    r = np.linalg.norm(X[:, :2], axis=1)
    keep = (X[:, 2] > HAND_BODY_Z) & (X[:, 2] < 0.32) & (r < 0.16) & (np.linalg.norm(X - MOUNT_H, axis=1) < 0.20)
    return X[keep]


def measure_tip(world, hand_p, hand_R, extrinsic, table_z=0.0):
    """Measure the stick tip in the hand frame from one front-depth frame.

    The farthest stick points from the mount point are the bottom rim the camera sees; their centroid lies about
    SURF_SHIFT toward the camera from the stick axis and AXIAL_SHIFT short of the tip (8 mm cylinder). Both shifts
    are undone. `world` must come from plus_grid.backproject_c (pixel centres). Calibration (work/ana/cal.py): on
    the execution frames of the three Plus demos (stick 0 / 13.7 / 29.4 deg, tip in the hand frame known from the
    expert's tip touches) the per-frame error is 0.6-1.8 mm (median, per axis), 1.8-2.8 mm (p90 of the norm).

    Returns:
        dict(tip_h, dir_h, n, n_far, length, ok) or None when the stick is not in view.
    """
    X = stick_points(world, hand_p, hand_R, table_z)
    if len(X) < 12:
        return None
    dist = np.linalg.norm(X - MOUNT_H, axis=1)
    far = X[dist > dist.max() - FAR_BAND]
    if len(far) < 3:
        return None
    c = far.mean(0)
    d = c - MOUNT_H
    d = d / (np.linalg.norm(d) + 1e-12)
    # visible-surface correction: away from the camera, perpendicular to the stick
    cam_h = (camera_centre(extrinsic) - hand_p) @ hand_R
    v = cam_h - c
    v_perp = v - (v @ d) * d
    tip = c - SURF_SHIFT * v_perp / (np.linalg.norm(v_perp) + 1e-12) + AXIAL_SHIFT * d
    d = tip - MOUNT_H
    length = float(np.linalg.norm(d))
    d = d / (length + 1e-12)
    # extent of the stick points along the stick: a short visible piece is a poor measurement
    s = (X - MOUNT_H) @ d
    ok = bool(len(far) >= 4 and s.max() - s.min() > 0.012 and 0.02 < length < 0.25)
    return {"tip_h": tip, "dir_h": d, "n": int(len(X)), "n_far": int(len(far)), "length": round(length, 4), "ok": ok}


def combine_tips(meas):
    """Median of good tip measurements (hand frame) and their spread (m)."""
    good = [m["tip_h"] for m in meas if m and m.get("ok")]
    if not good:
        return None, None
    T = np.array(good)
    med = np.median(T, axis=0)
    return med, float(np.median(np.linalg.norm(T - med, axis=1)))


def vertical_rotation(R_cur, dir_h):
    """Hand rotation (world) that points the stick direction `dir_h` (hand frame) straight down with the smallest
    rotation from R_cur."""
    w = np.asarray(R_cur) @ np.asarray(dir_h, dtype=float)
    w = w / np.linalg.norm(w)
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(w, down)
    ang = float(np.arccos(np.clip(w @ down, -1.0, 1.0)))
    return axis_angle_R(axis, ang) @ np.asarray(R_cur)


def stick_tilt(R, dir_h):
    """Angle (deg) of the stick from the vertical for hand rotation R."""
    w = np.asarray(R) @ np.asarray(dir_h, dtype=float)
    return float(np.degrees(np.arccos(np.clip(-w[2] / np.linalg.norm(w), -1.0, 1.0))))


def tcp_for_tip(tip_world, R, tip_h):
    """Native TCP position that puts the stick tip at `tip_world` with hand rotation R."""
    hand = np.asarray(tip_world, dtype=float) - np.asarray(R) @ np.asarray(tip_h, dtype=float)
    return hand + np.asarray(R) @ TCP_H


def tip_from_tcp(tcp, R, tip_h):
    """Stick tip (world) for a native TCP position and hand rotation R."""
    hand = np.asarray(tcp, dtype=float) - np.asarray(R) @ TCP_H
    return hand + np.asarray(R) @ np.asarray(tip_h, dtype=float)
