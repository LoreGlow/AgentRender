"""Local Linux consumer for the opt-in standalone UE game viewport plugin."""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
import mmap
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

    def __init__(self, pid, *, copy_threads=None):
        if sys.platform != "linux":
            raise RuntimeError("GameViewport requires Linux")
        if type(pid) is not int or pid <= 0:
            raise ValueError("Expected a positive game process id")
        if copy_threads is None:
            copy_threads = min(6, len(os.sched_getaffinity(0)))
        if type(copy_threads) is not int or not 1 <= copy_threads <= 16:
            raise ValueError("Expected 1 to 16 copy threads")
        self._threads = copy_threads
        self._pool = None
        self.pid = pid
        self._lock = threading.Lock()
        self._mapping = None
        self._fd = os.open(f"/dev/shm/ar_view_{pid}", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        info = os.fstat(self._fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            self.close()
            raise ValueError("Expected private game shared memory")

    def close(self):
        with self._lock:
            if self._fd != -1:
                if self._pool is not None:
                    self._pool.shutdown()
                    self._pool = None
                if self._mapping is not None:
                    self._mapping.close()
                    self._mapping = None
                os.close(self._fd)
                self._fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _copy(self, source, target):
        import numpy as np
        # Amortize dispatch with at least 1 MiB per worker. NumPy releases
        # the GIL for large numeric copies. The polling thread also copies.
        workers = min(self._threads, len(source), target.nbytes // (1 << 20))
        if workers < 2:
            np.copyto(target, source)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._threads - 1)
        rows = (len(source) + workers - 1) // workers
        pending = []
        try:
            for i in range(rows, len(source), rows):
                pending.append(self._pool.submit(np.copyto, target[i:i+rows], source[i:i+rows]))
            np.copyto(target[:rows], source[:rows])
            for job in pending:
                job.result()
        finally:
            # Never release the publication lock while any worker reads it.
            if any(not job.done() for job in pending):
                wait(pending)

    def _pixels(self, w, h):
        import numpy as np
        # The viewport producer grows the segment under LOCK_EX. Check
        # length on every read and remap only when the required size grows.
        size = _HEADER.size + w*h*4
        if os.fstat(self._fd).st_size < size:
            raise RuntimeError("Short viewport read")
        if self._mapping is None or len(self._mapping) < size:
            if self._mapping is not None:
                self._mapping.close()
                self._mapping = None
            try:
                self._mapping = mmap.mmap(self._fd, size, access=mmap.ACCESS_READ)
            except (OSError, MemoryError):
                return None
        return np.ndarray((h, w), np.uint32, buffer=self._mapping, offset=_HEADER.size)

    def read(self, *, after=0, out=None, after_ns=0, max_age_ms=None, region=None, step=1):
        """Poll once. Return None on contention, stale data or no new frame.

        after_ns uses time.monotonic_ns() at the render thread, not simulation time.
        region=(x, y, width, height) uses top-left coordinates. step selects
        every Nth row and column starting at the region origin. The result is
        an owned copy of exactly those pixels, without filtering or resizing.
        The original BGRA or RGBA bytes are retained, including back-buffer alpha.
        """
        import fcntl
        import numpy as np
        if type(step) is not int or not 1 <= step <= 4096:
            raise ValueError("Expected an integer step in [1, 4096]")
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
                if region is None:
                    x, y, width, height = 0, 0, w, h
                else:
                    if (not isinstance(region, (tuple, list)) or len(region) != 4
                            or any(type(n) is not int for n in region)):
                        raise ValueError("Expected integer region (x, y, width, height)")
                    x, y, width, height = region
                    if x < 0 or y < 0 or min(width, height) < 1 or x+width > w or y+height > h:
                        raise ValueError("Region outside viewport")
                shape = ((height+step-1)//step, (width+step-1)//step, 4)
                if out is None:
                    out = np.empty(shape, np.uint8)
                if (not isinstance(out, np.ndarray) or out.shape != shape
                        or out.dtype != np.uint8 or not out.flags.c_contiguous or not out.flags.writeable):
                    raise ValueError(f"Expected writable contiguous uint8 output {shape}")
                pixels = self._pixels(w, h)
                if pixels is None:
                    # Maintain support for systems that disallow file mappings.
                    pixels = np.empty((h, w), np.uint32)
                    if os.preadv(fd, [pixels], _HEADER.size) != pixels.nbytes:
                        raise RuntimeError("Short viewport read")
                # Copy whole four-byte pixels under the publication lock.
                self._copy(pixels[y:y+height:step, x:x+width:step], out.view(np.uint32)[..., 0])
                return GameFrame(out, "BGRA" if fmt == 1 else "RGBA", seq, pub, skipped, start, ready)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
