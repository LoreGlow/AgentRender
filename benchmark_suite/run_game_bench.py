"""Standalone UE game observation audit. Requires the local AgentRenderViewport plugin."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def summarize(data):
    """Keep producer publication counts separate from frames the latest-frame reader saw."""
    summary = data["summary"]
    result = {"verified": summary["verify_max_rgba"] == [0, 0, 0],
              "controls": summary["verify_max_rgba"],
              "off_fps": summary["off"]["completed_fps"],
              "sync_fps": summary["sync"]["completed_fps"]}
    for mode, key in (("async", "client"), ("pipelined", "pipeline_client"), ("immediate", "fresh_client")):
        producer = summary[mode]
        client = summary.get(key, {})
        age = client.get("age_ms")
        observed = age["n"] if age else 0
        result[mode] = dict(published=producer["published"], skipped=producer["skipped"],
                            observed=observed, frame_age_ms=age, copy_ms=client.get("copy_ms"),
                            fps=producer["completed_fps"], interval_ms=producer["interval_ms"])
        stats = [client.get(k, {}) for k in ("std", "age_ms", "copy_ms", "ready_ms")]
        valid = (0 < observed <= 50 and all(
            item.get("n") == observed and 0 <= item["p50"] <= item["p95"] and math.isfinite(item["p95"])
            for item in stats) and stats[0]["p50"] > 0)
        if producer["published"] != 50 or producer["skipped"] or not valid:
            result["verified"] = False
    return result


def measure(editor, project, out, timeout):
    out.mkdir()
    if os.geteuid() == 0:  # Local launcher may drop privileges.
        os.chown(out, 65534, 65534)
    log = out/"game.log"
    cmd = [editor, project, "-game", "-vulkan", "-RenderOffscreen", "-nosound", "-NoLiveCoding",
           "-unattended", "-nosplash", "-windowed", "-ResX=1280", "-ResY=720", "-ForceRes",
           "-NoVSync", "-ARViewport", "-ARViewportAudit", "-ARViewportPipelined",
           "-benchmark", "-fps=60", "-benchmarkseconds=9",
           "-ini:Engine:[/Script/Engine.RendererSettings]:r.DefaultBackBufferPixelFormat=0",
           f"-abslog={log}"]
    with (out/"stdout.log").open("w") as stream:
        game = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            trace = out/"frames.json"
            probe = subprocess.run([sys.executable, HERE/"probe_viewport.py", log, "--out", trace,
                                    "--timeout", str(timeout)], timeout=timeout+10,
                                   stdout=stream, stderr=subprocess.STDOUT)
            game_status = game.wait(timeout=60)
        finally:
            if game.poll() is None:
                os.killpg(game.pid, signal.SIGTERM)
                try:
                    game.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(game.pid, signal.SIGKILL)
                    game.wait()
    if not trace.is_file() or "summary" not in (data := json.loads(trace.read_text())):
        raise RuntimeError(f"Incomplete game trace in {out}")
    result = summarize(data)
    result.update(game_exit=game_status, probe_exit=probe.returncode)
    result["verified"] &= probe.returncode == 0 and game_status == 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path, required=True, help="UnrealEditor or local launcher")
    parser.add_argument("--projects", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=330)
    args = parser.parse_args()
    projects = [p.resolve(strict=True) for p in args.projects]
    if (any(p.suffix != ".uproject" for p in projects) or
            len({p.stem for p in projects}) != len(projects) or args.timeout < 1):
        parser.error("Expected unique .uproject names and a positive timeout")
    out = args.out.resolve()
    out.mkdir(parents=True)
    editor = args.editor.resolve(strict=True)
    report = {}
    for project in projects:
        try:
            result = measure(editor, project, out/project.stem, args.timeout)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result = dict(verified=False, error=str(exc))
        report[project.stem] = result
        (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(project.stem, result["verified"], flush=True)
    return 0 if all(v["verified"] for v in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
