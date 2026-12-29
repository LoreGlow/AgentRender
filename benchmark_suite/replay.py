"""Frozen, filename-independent benchmark. No selection or retries based on scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentrender import AgentRenderClient
from agentrender.platform_utils import resolve_blender_bin


def check(result):
    if not result.get("ok"):
        raise RuntimeError(result)
    return result


def run(path, args, mode):
    folder = args.out.resolve() / path.stem / mode
    folder.mkdir(parents=True, exist_ok=False)
    port = args.port
    pose = folder / "camera.json"
    code = ("import bpy,json; s=bpy.context.scene; "
            f"json.dump([s.camera.data.lens,s.frame_current,{{o.name:o.data.energy for o in s.objects if o.type=='LIGHT' and not o.hide_render}}],open({str(pose)!r},'w'))")
    cmd = [resolve_blender_bin(), "-b", "--disable-autoexec", "-t", "16", str(path.resolve()),
           "--python-expr", code, "-P", str(ROOT / "agentrender/backends/blender_daemon.py"),
           "--", "--port", str(port), "--out", str(folder)]
    env = dict(os.environ, AR_NATIVE_BACKEND="nvidia", AR_CUDA_PNG_COMPRESSION="0",
               AR_NVIDIA_DENOISER="scene", AGENTRENDER_ACCEL="cuda")
    cli = AgentRenderClient(port=port, timeout=300)
    rows = []
    w, h = args.width, args.height
    host = np.empty((h, w, 4), np.uint8)
    with open(folder / "daemon.log", "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"Blender exited, see {folder}")
            try:
                if cli.ping().get("ok"):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(.25)
        else:
            raise TimeoutError("Blender startup")
        lens, frame, lights = json.loads(pose.read_text())
        scene = check(cli.inspect_scene(max_objects=5000))
        (folder / "scene.json").write_text(json.dumps(scene))
        targets = sorted([o for o in scene["objects"] if o.get("ndc") and o["ndc"][2] > 0],
                         key=lambda o: sum((v - .5)**2 for v in o["ndc"][:2]))
        if not targets:
            raise ValueError("No projected meshes")
        common = dict(w=w, h=h, samples=args.samples)
        for tier in ("strict", "balanced", "relaxed"):
            strict = tier == "strict"
            check(cli.set_camera(focal_length_mm=lens))
            def ref(name):
                return check(cli.render_explicit(
                    "cycles_persist_baseline", out=name, deterministic_1px=strict,
                    quality_mode="strict_1px" if strict else "near_lossless",
                    use_adaptive_sampling=not strict, **common))
            before = folder / (tier + "_warm.png")
            if mode == "ref":
                ref(before.name)
            else:
                check(cli.render_nvidia(tier, output_format=args.format, out=before.name, **common))
            changes = [.85, None, 1.2, None, 1.05]
            if lights:
                changes.append("light")
            for i, factor in enumerate(changes):
                if factor == "light":
                    light = max(lights, key=lights.get)
                    energy = .6 * lights[light]
                    check(cli.set_light(light, energy=energy))
                    change = dict(light=light, energy=energy)
                elif factor:
                    check(cli.set_camera(focal_length_mm=lens * factor))
                    change = dict(lens=lens * factor)
                else:
                    obj = targets[(i // 2) % len(targets)]
                    size = max(b - a for a, b in zip(obj["bbox"]["min"], obj["bbox"]["max"]))
                    dx = max(size * .1, .001) * (1 if i == 1 else -1)
                    check(cli.move(obj["name"], dx=dx))
                    change = dict(obj=obj["name"], dx=dx)
                file = folder / f"{tier}_{i}_{mode}.png"
                start = time.perf_counter()
                if mode == "ref":
                    result = ref(file.name)
                else:
                    result = check(cli.render_nvidia(tier, local_edit=True, output_format=args.format,
                                                      out=file.name, **common))
                    if args.format == "shm":
                        cli.read_shm_frame(result, out=host)
                elapsed = 1000 * (time.perf_counter() - start)
                if mode == "fast" and args.format == "shm":
                    Image.fromarray(host).save(file, compress_level=0)
                if result["telemetry"]["compute_device_type"] != "OPTIX":
                    raise RuntimeError(result)
                row = dict(scene=path.stem, tier=tier, step=i, edit=change, frame=frame,
                           before=str(before), result=dict(file=str(file), ms=elapsed, response=result))
                rows.append(row)
                before = file
                print(path.stem, mode, tier, i, round(elapsed), result.get("promotion_reason"), flush=True)
            for r in reversed(rows[-len(changes):]):
                edit = r["edit"]
                if "obj" in edit:
                    check(cli.move(edit["obj"], dx=-edit["dx"]))
                if "light" in edit:
                    check(cli.set_light(light, energy=lights[light]))
        return rows
    finally:
        try:
            cli.shutdown()
            proc.wait(timeout=15)
        except Exception:
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19983)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--format", default="png", choices=("png", "shm"))
    args = parser.parse_args()
    for index, scene in enumerate(args.scenes):
        # Independent daemons prevent the second renderer reusing BVHs built by the first.
        order = ("fast", "ref") if index % 2 else ("ref", "fast")
        runs = {mode: run(scene, args, mode) for mode in order}
        if len(runs["ref"]) != len(runs["fast"]):
            raise RuntimeError("Incomplete run")
        pairs = []
        for ref, fast in zip(runs["ref"], runs["fast"]):
            if any(ref[k] != fast[k] for k in ("scene", "tier", "step", "edit", "frame")):
                raise RuntimeError("Different edit sequences")
            ref["ref"] = ref.pop("result")
            ref["fast"] = fast["result"]
            pairs.append(ref)
        (args.out / scene.stem / "timing.json").write_text(json.dumps(pairs, indent=1))
