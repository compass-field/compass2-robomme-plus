"""Agent-side client for the RoboMME-Plus training simulator (inside the sandbox).

    from plus_sim import PlusSim
    sim = PlusSim()                       # socket: $PLUS_SIM_SOCKET or /run/harness/sim.sock
    sim.status()                          # budget, starts used/left, training seeds (no start)
    obs = sim.reset(policy_revision="<hash of your saved code>", seed=<training seed>)  # COUNTS ONE START
    video = sim.frames(0, 32)             # conditioning-video frames of the last observation
    obs = sim.step(action)                # joint_angle: 7 joints + gripper (-1 closed, +1 open)
    sim.close()                           # ends the rollout; the start still counts

CLI: python plus_sim.py status
"""
import os
import socket
import sys

import numpy as np

import wire


class PlusSim:
    def __init__(self, path=None):
        self.path = path or os.environ.get("PLUS_SIM_SOCKET", "/run/harness/sim.sock")
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.path)

    def _call(self, method, **kwargs):
        wire.send(self.sock, {"method": method, "kwargs": kwargs})
        resp = wire.recv(self.sock)
        if not resp["ok"]:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def status(self):
        return self._call("status")

    def reset(self, *, policy_revision, seed=None, episode=None):
        return self._call("reset", policy_revision=policy_revision, seed=seed, episode=episode)

    def observe(self):
        return self._call("observe")

    def frames(self, start=0, count=32):
        return self._call("frames", start=start, count=count)

    def step(self, action):
        return self._call("step", action=np.asarray(action, dtype=float))

    def close(self):
        return self._call("close")


if __name__ == "__main__":
    import json
    if sys.argv[1:] == ["status"]:
        print(json.dumps(PlusSim().status(), indent=2))
    else:
        print(__doc__)
