"""Local Linux consumer for the opt-in standalone UE game viewport plugin."""
from dataclasses import dataclass
import os
import stat
import struct
import sys
import threading
import time

_HEADER = struct.Struct("<5Q4IQ")
_MAGIC = 0x31574549565241


@dataclass(frozen=True)
class GameFrame:
    pixels: object
    order: str
    sequence: int
    publication: int
    skipped: int
    submitted_ns: int
    published_ns: int


class GameViewport:
    """Single-reader latest-frame stream. Each read returns owned pixels unless out is supplied."""

    def __init__(self, pid):
        if sys.platform != "linux":
            raise RuntimeError("GameViewport requires Linux")
        if type(pid) is not int or pid <= 0:
            raise ValueError("Expected a positive game process id")
        self.pid = pid
        self._lock = threading.Lock()
        self._fd = os.open(f"/dev/shm/ar_view_{pid}", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        info = os.fstat(self._fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            self.close()
            raise ValueError("Expected private game shared memory")

    def close(self):
        with self._lock:
            if self._fd != -1:
                os.close(self._fd)
                self._fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, *, after=0, out=None, after_ns=0, max_age_ms=None):
        """Poll once. Return None on contention, stale data or no new frame.

        after_ns uses time.monotonic_ns() at the render thread, not simulation time.
        The original BGRA or RGBA bytes are retained, including back-buffer alpha.
        """
        import fcntl
        import numpy as np
        with self._lock:
            fd = self._fd
            if fd < 0:
                raise ValueError("Closed viewport")
            # Polling an unchanged frame must not contend with the producer.
            # This unlocked hint can only defer a poll. All accepted data is
            # checked again under the lock, including its sequence and PID.
            if after > 0:
                hint = os.pread(fd, 8, 8)
                if len(hint) == 8 and int.from_bytes(hint, "little") <= after:
                    return None
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            try:
                raw = os.pread(fd, _HEADER.size, 0)
                if not raw:
                    return None
                if len(raw) != _HEADER.size:
                    raise RuntimeError("Truncated viewport header")
                magic, seq, start, ready, skipped, w, h, fmt, pid, pub = _HEADER.unpack(raw)
                if (magic != _MAGIC or pid != self.pid or not 0 < w <= 4096 or not 0 < h <= 4096
                        or fmt not in (1, 2) or not 0 < start <= ready or not 0 < pub <= seq):
                    raise RuntimeError("Invalid viewport header")
                if seq <= after or start <= after_ns:
                    return None
                if max_age_ms is not None and time.monotonic_ns() - start > max_age_ms * 1e6:
                    return None
                if out is None:
                    out = np.empty((h, w, 4), np.uint8)
                if (not isinstance(out, np.ndarray) or out.shape != (h, w, 4)
                        or out.dtype != np.uint8 or not out.flags.c_contiguous or not out.flags.writeable):
                    raise ValueError(f"Expected writable contiguous uint8 output {(h,w,4)}")
                if os.preadv(fd, [out], _HEADER.size) != out.nbytes:
                    raise RuntimeError("Short viewport read")
                return GameFrame(out, "BGRA" if fmt == 1 else "RGBA", seq, pub, skipped, start, ready)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
