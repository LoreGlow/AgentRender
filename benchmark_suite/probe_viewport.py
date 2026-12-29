"""Measure a standalone Linux UE game launched with -ARViewport -ARViewportAudit."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.viewport import GameViewport


def follow(log, timeout):
    deadline = time.monotonic() + timeout
    frames, seq, host = [], 0, None
    while time.monotonic() < deadline:
        text = log.read_text(errors="ignore") if log.exists() else ""
        match = re.search(r"Enabled /dev/shm/ar_view_(\d+)", text)
        if match:
            break
        if "Log file closed" in text or "Fatal error" in text:
            raise RuntimeError("Viewport plugin did not start")
        time.sleep(.15)
    else:
        raise TimeoutError("Viewport startup")
    with GameViewport(int(match[1])) as viewport:
        check = time.monotonic()
        while time.monotonic() < deadline:
            start = time.monotonic_ns()
            frame = viewport.read(after=seq, out=host)
            now = time.monotonic_ns()
            if frame is not None:
                host, seq = frame.pixels, frame.sequence
                probe = host[::24, ::24, :3]
                frames.append(dict(sequence=seq, publication=frame.publication, skipped=frame.skipped,
                                   shape=host.shape, order=frame.order, std=float(probe.std()),
                                   sample_sum=int(probe.sum()), copy_ms=(now-start)/1e6,
                                   ready_ms=(frame.published_ns-frame.submitted_ns)/1e6,
                                   age_ms=(now-frame.submitted_ns)/1e6))
            if time.monotonic() >= check:
                text = log.read_text(errors="ignore")
                if "ARProbe 425 " in text or "Log file closed" in text or "Fatal error" in text:
                    break
                check = time.monotonic() + .25
            time.sleep(.001)
    return frames


def stats(values):
    return dict(n=len(values), p50=float(np.median(values)), p95=float(np.percentile(values,95)))


def analyze(text, frames):
    probe = [list(map(int, r)) for r in re.findall(r"ARProbe (\d+) (\d+) (\d+) (\d+) (\d+)", text)]
    verify = list(map(int, re.findall(r"ARVerify frame=\d+ max=(-?\d+)", text)))
    if [r[0] for r in probe] != list(range(1,426)):
        raise RuntimeError(f"Incomplete trace ({len(probe)} rows)")
    boundaries = {int(k): int(v) for k, v in re.findall(r"ARBoundary (\d+) (\d+)", text)}
    summary = dict(verify_max_rgba=verify)
    pipeline = bool(re.search(r"(?i)\s-ARViewportPipelined\b", text))
    phases = {"off": (1, 5), "async": (2,) if pipeline else (2, 4), "sync": (3,), "immediate": (6,)}
    if pipeline:
        phases["pipelined"] = (4,)
    for label, blocks in phases.items():
        rows = [r for r in probe if r[0]//60 in blocks and r[0]%60 >= 10]
        intervals = [(r[1]-probe[r[0]-2][1])/1e6 for r in rows]
        seconds = sum(boundaries[60*(b+1)] - boundaries[60*b] for b in blocks) / 1e9
        summary[label] = dict(completed_fps=60*len(blocks)/seconds, callback_ms=stats([r[2]/1e6 for r in rows]), interval_ms=stats(intervals),
                              submission_fps=1000/float(np.mean(intervals)), published=sum(r[3]-probe[r[0]-2][3] for r in rows),
                              skipped=sum(r[4]-probe[r[0]-2][4] for r in rows))
    for phase, key in (("async", "client"), ("pipelined", "pipeline_client"), ("immediate", "fresh_client")):
        if phase not in phases:
            continue
        samples = [f for f in frames if f["sequence"]//60 in phases[phase] and f["sequence"]%60 >= 10]
        if samples:
            summary[key] = {k:stats([r[k] for r in samples]) for k in ("copy_ms","age_ms","ready_ms","std")}
            if key == "client":
                summary["different_sums"] = len({r["sample_sum"] for r in samples})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=330)
    args = parser.parse_args()
    frames = follow(args.log, args.timeout)
    args.out.write_text(json.dumps(dict(frames=frames)))
    summary = analyze(args.log.read_text(errors="ignore"), frames)
    args.out.write_text(json.dumps(dict(frames=frames, summary=summary), indent=2))
    print(summary)
    if summary["verify_max_rgba"] != [0, 0, 0] or "client" not in summary or "fresh_client" not in summary:
        raise SystemExit("Missing or failed readback controls")
    expected = {"async": 100, "immediate": 50}
    if "pipelined" in summary:
        expected["async"] = expected["pipelined"] = 50
        if "pipeline_client" not in summary:
            raise SystemExit("No pipeline frames reached the client")
    if any(summary[k]["published"] != n for k, n in expected.items()):
        raise SystemExit("Missed a measured publication. See skipped counts and raw frame sequence.")
