"""Pickle-free framing shared by the trusted sim server and the sandboxed client.

Message = 8-byte header (json length, npz length) + JSON + NPZ. Arrays in the JSON tree
are replaced by {"__nd__": "a<i>"} and stored in the NPZ (loaded with allow_pickle=False).
Depends only on numpy and the standard library.
"""
import io
import json
import struct

import numpy as np


def _split(obj, arrays):
    if isinstance(obj, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {"__nd__": key}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _split(v, arrays) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_split(v, arrays) for v in obj]
    return obj


def _join(obj, arrays):
    if isinstance(obj, dict):
        if set(obj) == {"__nd__"}:
            return arrays[obj["__nd__"]]
        return {k: _join(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_join(v, arrays) for v in obj]
    return obj


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def send(sock, obj):
    arrays = {}
    tree = json.dumps(_split(obj, arrays)).encode()
    blob = b""
    if arrays:
        bio = io.BytesIO()
        np.savez(bio, **arrays)
        blob = bio.getvalue()
    sock.sendall(struct.pack("!II", len(tree), len(blob)) + tree + blob)


def recv(sock):
    n_tree, n_blob = struct.unpack("!II", _recv_exact(sock, 8))
    tree = json.loads(_recv_exact(sock, n_tree))
    arrays = {}
    if n_blob:
        with np.load(io.BytesIO(_recv_exact(sock, n_blob)), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    return _join(tree, arrays)
