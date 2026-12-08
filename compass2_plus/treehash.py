"""Git object ids computed from files on disk, without git.

``tree_id(path)`` equals ``git rev-parse <commit>^{tree}`` when ``path`` holds exactly
the files of that commit with the same bytes and executable bits. ``__pycache__``
directories are skipped: every frozen tag ignores them (``.gitignore``) and the
dispatcher runs with PYTHONDONTWRITEBYTECODE=1.
"""
import hashlib
import os
import stat
from pathlib import Path

SKIP_DIRS = {"__pycache__"}


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _entries(path: Path, files: list, prefix: str):
    out = []
    for name in sorted(os.listdir(path)):
        p = path / name
        st = os.lstat(p)
        rel = prefix + name
        if stat.S_ISLNK(st.st_mode):
            out.append(("120000", name, blob_id(os.readlink(p).encode()), False))
            files.append((rel, "120000"))
        elif stat.S_ISDIR(st.st_mode):
            if name in SKIP_DIRS or name == ".git":
                continue
            sub = _tree(p, files, rel + "/")
            if sub is not None:
                out.append(("40000", name, sub, True))
        elif stat.S_ISREG(st.st_mode):
            mode = "100755" if st.st_mode & stat.S_IXUSR else "100644"
            out.append((mode, name, blob_id(p.read_bytes()), False))
            files.append((rel, mode))
    return out


def _tree(path: Path, files: list, prefix: str):
    ents = _entries(path, files, prefix)
    if not ents:
        return None                      # git does not record empty directories
    # git sorts tree entries by name, with directories compared as "name/"
    ents.sort(key=lambda e: e[1] + "/" if e[3] else e[1])
    body = b"".join(f"{m} {n}".encode() + b"\0" + bytes.fromhex(h) for m, n, h, _ in ents)
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def tree_id(path) -> str:
    """Git tree id of the directory ``path`` as it is on disk."""
    return _tree(Path(path), [], "") or hashlib.sha1(b"tree 0\0").hexdigest()


def file_list(path):
    """Relative paths and git modes of the files that ``tree_id`` hashes."""
    files = []
    _tree(Path(path), files, "")
    return files
