"""Compare sequential and grouped edits on a disposable daemon. Files are never saved back to the project."""
import argparse
from collections import Counter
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
from agentrender.metrics import compute_image_metrics, evaluate_quality_tiers
from agentrender.platform_utils import resolve_blender_bin

TIERS = ("strict", "balanced", "relaxed")


def check(resp):
    if not resp.get("ok"):
        raise RuntimeError(resp)
    return resp


def launch(args):
    scene, out = args.scene.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, AR_NATIVE_BACKEND="nvidia", AGENTRENDER_ACCEL="cuda")
    if args.ue:
        if os.geteuid() == 0:
            os.chown(out, 65534, 65534)
        env.update(AR_UE_HOST="127.0.0.1", AR_UE_PORT=str(args.port), AR_UE_OUT_DIR=str(out))
        cmd = [env["AR_UE_EDITOR_BIN"], str(scene), args.ue, "-vulkan", "-RenderOffscreen",
               "-unattended", "-nosound", "-NoLiveCoding", "-nosplash", "-abslog="+str(out/"editor.log"),
               "-ExecCmds=py "+str(ROOT/"agentrender/backends/ue_daemon.py")]
    else:
        # Apply one identical focal-length sweep to every input, without saving the blend file.
        keyframes = """import bpy
s=bpy.context.scene
cam=s.camera.data
lens=cam.lens
cam.animation_data_clear()
for f, scale in enumerate((1., .95, 1.05, 1.1), 1):
    cam.lens=lens*scale
    cam.keyframe_insert(data_path='lens',frame=f)
s.frame_set(1)
"""
        cmd = [resolve_blender_bin(), "-b", "--disable-autoexec", "-t", "16", str(scene),
               "--python-expr", keyframes, "-P", str(ROOT/"agentrender/backends/blender_daemon.py"),
               "--", "--port", str(args.port), "--out", str(out)]
    with (out/"log.txt").open("w") as log:
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


def compare(folder, name, ref, fast):
    paths = [folder/(name + k + ".png") for k in ("_ref", "_fast")]
    for path, arr in zip(paths, (ref, fast)):
        Image.fromarray(arr).save(path, compress_level=1)
    m = compute_image_metrics(*map(str, reversed(paths)))
    return dict(metrics=m, passes={k:v["pass"] for k,v in evaluate_quality_tiers(m).items()})


def run(cli, args):
    opts = dict(w=640, h=360, samples=4)
    engine = "ue" if args.ue else "blender"
    objects = check(cli.inspect_scene(max_objects=4096))["objects"]
    counts = Counter(o["name"] for o in objects)
    mesh = "StaticMeshActor" if args.ue else "MESH"
    targets = [o for o in objects if o["type"] == mesh and counts[o["name"]] == 1]
    targets.sort(key=lambda o: sum((v-.5)**2 for v in o.get("ndc", [20,20])[:2]))
    targets = targets[:24]
    if not targets:
        raise RuntimeError("No uniquely named meshes")
    def edits(offset):
        result = []
        for o in targets:
            extent = max(y-x for x,y in zip(o["bbox"]["min"],o["bbox"]["max"]))
            loc = list(o["loc"])
            loc[0] += max(extent, .001)*offset
            result.append(dict(obj=o["name"], location=loc))
        return result
    def positions():
        return {o["name"]:o["loc"] for o in check(cli.inspect_scene(max_objects=4096))["objects"]
                if o["name"] in names}
    names = {o["name"] for o in targets}
    host = np.empty((360,640,4), np.uint8)
    def observe(tier):
        resp = check(cli.render_nvidia(tier, engine=engine, **opts))
        cli.read_shm_frame(resp, out=host)
        return resp
    def layout(group, commands):
        if group:
            check(cli.transform_many(commands))
        else:
            for edit in commands:
                check(cli.transform(**edit))
    results = dict(engine=engine, scene=str(args.ue or args.scene), count=len(names), edits=[], animation=[])
    for i,tier in enumerate(TIERS):
        base = edits(0)
        layout(True, base)
        observe(tier)
        observe(tier)
        before = host.copy()
        change = edits(.05)
        frames, timing, locations = {}, {}, {}
        for key in (("serial", "batch") if i % 2 == 0 else ("batch", "serial")):
            layout(True, base)
            observe(tier)
            start = time.perf_counter()
            layout(key == "batch", change)
            edit = time.perf_counter()
            resp = observe(tier)
            stop = time.perf_counter()
            timing[key] = dict(edit_ms=(edit-start)*1000, total_ms=(stop-start)*1000, response=resp)
            frames[key] = host.copy()
            locations[key] = positions()
        if locations["batch"] != locations["serial"] or set(locations["batch"]) != names:
            raise RuntimeError("Mismatched placements")
        pixel_change = np.abs(before.astype(np.int16)-frames["serial"]).max(axis=2)>5
        result = dict(tier=tier, timings=timing, positions=locations, changed=int(pixel_change.sum()),
                      **compare(args.out,tier,frames["serial"],frames["batch"]))
        results["edits"].append(result)
        print(tier, [round(r["edit_ms"],3) for r in timing.values()], result["passes"], flush=True)
    (args.out/"results.json").write_text(json.dumps(results,indent=2))
    if not args.ue:
        layout(True, edits(0))
        for i,tier in enumerate(TIERS):
            opts2=dict(opts, output_format="shm", nvidia_tier=tier, cache_frame=False,
                       quality_mode="strict_1px" if tier=="strict" else "near_lossless")
            outputs, timing = {}, {}
            for key in (("serial", "batch") if i % 2 == 0 else ("batch", "serial")):
                # Changing BVH policy can cost an extra rebuild on the second render.
                for _ in range(2):
                    check(cli.render_explicit("cycles_opt", frame=1, **opts2))
                pixels = np.empty((4,360,640,4),np.uint8)
                start = time.perf_counter()
                if key=="serial":
                    for j in range(4):
                        resp = check(cli.render_explicit("cycles_opt", frame=j+1, **opts2))
                        cli.read_shm_frame(resp, out=pixels[j])
                else:
                    resp = check(cli.render_animation_batch(1,4,tier=tier,**opts))
                    cli.read_shm_frame(resp, out=pixels)
                timing[key] = 1000*(time.perf_counter()-start)
                outputs[key] = pixels
            metrics = [compare(args.out,f"anim_{tier}_{j}",outputs["serial"][j],outputs["batch"][j]) for j in range(4)]
            changes = [int(np.any(outputs["serial"][j]!=outputs["serial"][j-1],axis=2).sum()) for j in range(1,4)]
            if not all(changes):
                print("Warning: unchanged reference frames", changes, flush=True)
            results["animation"].append(dict(tier=tier, timings=timing, metrics=metrics, changes=changes))
            print(tier,timing,changes,[r["passes"][tier] for r in metrics],flush=True)
            (args.out/"results.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ue",help="Map path inside the UE project")
    ap.add_argument("--port", type=int, default=19986)
    args = ap.parse_args()
    cli = AgentRenderClient(port=args.port)
    import socket
    with socket.socket() as test:
        test.bind(("127.0.0.1", args.port))
    proc = launch(args)
    ready = False
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise RuntimeError("Startup failed")
            try:
                ping = check(cli.ping())
                ready = True
                break
            except OSError:
                time.sleep(.25)
        if not ready:
            raise TimeoutError("Startup timed out")
        print(ping,flush=True)
        if ping["accelerator"] != "cuda":
            raise RuntimeError("No CUDA backend")
        run(cli, args)
    finally:
        if ready:
            cli.shutdown()
        else:
            proc.terminate()
        proc.wait(timeout=40)
