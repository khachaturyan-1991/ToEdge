"""Small caches for values derived from file contents, invalidated by file metadata."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from copy import deepcopy
from pathlib import Path
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


def file_stat_key(path: Path) -> tuple | None:
    """
    Return a key that changes whenever `path`'s contents may have changed, or None if it is not a file.

    Uses size, inode, mtime and ctime in nanoseconds, so in-place rewrites, replacements via
    `os.replace` and hardlink swaps all produce a new key.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    return (str(path.resolve()), st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns)


def tree_stat_key(directory: Path) -> tuple | None:
    """Return a metadata key over every file under `directory` (relative path + stat), or None."""
    if not directory.is_dir():
        return None
    entries: list[tuple] = []
    for p in sorted(directory.rglob("*")):
        try:
            if not p.is_file():
                continue
            st = p.stat()
        except OSError:
            continue
        entries.append((p.relative_to(directory).as_posix(), st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns))
    return (str(directory.resolve()), tuple(entries))


class StatCache(Generic[T]):
    """
    Thread-safe LRU cache keyed by file metadata.

    Values are deep-copied on the way in and out so callers can mutate results freely.
    Exceptions raised by the loader are not cached.
    """

    def __init__(self, maxsize: int = 64):
        self._maxsize = max(1, int(maxsize))
        self._data: OrderedDict[Hashable, T] = OrderedDict()
        self._lock = Lock()

    def get_or_compute(self, key: Hashable | None, compute: Callable[[], T]) -> T:
        if key is None:
            return compute()
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return deepcopy(self._data[key])
        value = compute()
        with self._lock:
            self._data[key] = deepcopy(value)
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
