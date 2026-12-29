"""Compare two owned pixel copies from one locked UE publication on Linux."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.viewport import GameViewport


def compare(pid, limit, baseline):
    spec = importlib.util.spec_from_file_location("baseline_viewport", baseline)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    samples = []
    deadline = time.monotonic() + 60
    seq = 0
    full = small = crop = None
    with GameViewport(pid) as guard, GameViewport(pid) as stream, original.GameViewport(pid) as old:
        while len(samples) < limit and time.monotonic() < deadline:
            time.sleep(.0005)
            try:
                fcntl.flock(guard._fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                if full is None:
                    frame = stream.read()
                    if frame is None:
                        continue
                    full = frame.pixels
                    dest = np.empty_like(full)
                    h, w = full.shape[:2]
                    x, y = w//3, h//3
                    box = (x, y, w//4, h//4)
                    crop = np.empty((h//4, w//4, 4), np.uint8)
                    small = np.empty_like(full[::4, ::4])
                index = len(samples)
                kind = ("full", "step", "crop")[index%3]
                region = box if kind == "crop" else None
                step = 4 if kind == "step" else 1
                out = small if kind == "step" else crop if kind == "crop" else dest
                ref = full if kind == "full" else np.empty_like(out)
                times = {}
                for fast in ((True, False) if index%4 < 2 else (False, True)):
                    start = time.perf_counter_ns()
                    if fast:
                        frame = stream.read(after=seq, region=region, step=step, out=out)
                    else:
                        frame = old.read(after=seq, out=full)
                        if frame is not None and kind != "full":
                            source = full[::4, ::4] if kind == "step" else full[y:y+h//4, x:x+w//4]
                            ref.view(np.uint32)[:] = source.view(np.uint32)
                    times[fast] = (time.perf_counter_ns()-start)/1e6
                    if frame is None:
                        break
                    if len(times) == 1:
                        first = frame.sequence
                if frame is None:
                    continue
                if frame.sequence != first:
                    raise RuntimeError("Unstable publication")
                seq = frame.sequence
            finally:
                fcntl.flock(guard._fd, fcntl.LOCK_UN)
            samples.append(dict(sequence=seq, skipped=frame.skipped, type=kind,
                                shape=full.shape, base_ms=times[False], opt_ms=times[True],
                                identical=np.array_equal(ref, out), std=float(out[..., :3].std())))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted baseline viewport.py")
    parser.add_argument("--limit", type=int, default=360)
    args = parser.parse_args()
    for _ in range(900):
        text = args.log.read_text(errors="ignore") if args.log.exists() else ""
        match = re.search(r"Enabled /dev/shm/ar_view_(\d+)", text)
        if match:
            data = compare(int(match[1]), args.limit, args.baseline)
            args.out.write_text(json.dumps(data, indent=2))
            if len(data) != args.limit or not all(row["identical"] for row in data):
                raise RuntimeError("Incomplete or mismatched samples")
            break
        if "Log file closed" in text or "Fatal error" in text:
            raise RuntimeError("Viewport failed to start")
        time.sleep(.2)
    else:
        raise TimeoutError("Viewport startup")
