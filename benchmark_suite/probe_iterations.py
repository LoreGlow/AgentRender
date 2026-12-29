"""Measure changing-camera tier switches, spatial queries and native Blender exposure sweeps."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from probe_edits import AgentRenderClient, ROOT, TIERS, check, compare, launch, resolve_blender_bin
from score_general import accepted
from agentrender.metrics import compute_image_metrics, evaluate_quality_tiers


def observe(cli, result):
    return cli.read_shm_frame(check(result))


def spatial(cli, ue):
    objects = check(cli.inspect_scene(max_objects=4096))["objects"]
    names = Counter(o["name"] for o in objects)
    meshes = [o for o in objects if names[o["name"]] == 1 and
              o["type"] == ("StaticMeshActor" if ue else "MESH")]
    meshes.sort(key=lambda o: sum((v-.5)**2 for v in o.get("ndc", [20, 20])[:2]))
    group = meshes[:24]
    assert len(group) >= 2
    checks = [{"obj": o["name"], "support": group[i-1]["name"]} for i,o in enumerate(group)]
    def shift(offset):
        commands = []
        for obj in group:
            loc = list(obj["loc"])
            box = obj["bbox"]
            loc[0] += offset * max(b-a for a,b in zip(box["min"], box["max"]))
            commands.append(dict(obj=obj["name"], location=loc))
        return commands

    rows = []
    for i in range(7):
        print(f"Placement round {i} with {len(group)} meshes", flush=True)
        edits = shift((i+1)*.01)
        outputs, timing = {}, {}
        for key in (("serial", "group", "batch") if i % 2 else ("batch", "group", "serial")):
            check(cli.transform_many(shift(0)))
            begin = time.perf_counter()
            if key == "serial":
                for edit in edits:
                    check(cli.transform(**edit))
            else:
                check(cli.transform_many(edits))
            mid = time.perf_counter()
            if key == "batch":
                results = check(cli.verify_spatial_many(checks))["results"]
            else:
                results = [check(cli.verify_spatial(**q)) for q in checks]
            end = time.perf_counter()
            timing[key] = dict(total_ms=1000*(end-begin), check_ms=1000*(end-mid))
            outputs[key] = [{k:v for k,v in r.items() if k != "ms"} for r in results]
        rows.append(dict(timing=timing, match=outputs["serial"]==outputs["group"]==outputs["batch"],
                         outputs=outputs))
    check(cli.transform_many(shift(0)))
    return dict(count=len(group), warmup=rows[0], measured=rows[1:])


def blender(args, folder, stable):
    folder.mkdir(parents=True)
    # A probe-only reference dispatch applies the EV before a full render,
    # restoring it before the next request. Both paths include client copying.
    code = f"""import sys, bpy
sys.path.insert(0, {str(ROOT)!r})
import agentrender.backends.blender_daemon as d
handle=d.handle_request
def hook(req):
    if req.get("op")=="probe_lens":
        return dict(ok=True, lens=bpy.context.scene.camera.data.lens)
    if req.get("op")!="probe_full":
        return handle(req)
    view=bpy.context.scene.view_settings
    original=view.exposure
    try:
        view.exposure=req.pop("value")
        return handle(dict(req,op="render"))
    finally:
        view.exposure=original
d.handle_request=hook
d.main()
"""
    cmd=[resolve_blender_bin(), "-b", "--disable-autoexec", "-t", "16", str(args.scene.resolve()),
         "--python-exit-code", "3", "--python-expr", code, "--", "--port", str(args.port), "--out", str(folder.resolve())]
    env=dict(os.environ,AR_OPTIX_STABLE_BVH=str(int(stable)),AR_NATIVE_BACKEND="nvidia",AGENTRENDER_ACCEL="cuda")
    with (folder/"daemon.log").open("w") as log:
        return subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)


def measure(cli, args, stable, folder):
    common = dict(w=args.width,h=args.height,samples=args.samples)
    lens = check(cli._call(dict(op="probe_lens")))["lens"]
    rows = []
    for idx,tier in enumerate(["balanced","balanced","strict","balanced","relaxed","strict","relaxed","balanced","strict","balanced","relaxed"]):
        start = time.perf_counter()
        check(cli.set_camera(focal_length_mm=lens*(1+.024*idx)))
        resp = check(cli.render_nvidia(tier, **common))
        pixels = observe(cli,resp)
        ms = (time.perf_counter()-start)*1000
        if resp["telemetry"]["compute_device_type"] != "OPTIX":
            raise RuntimeError(resp)
        Image.fromarray(pixels).save(folder/f"{idx}.png",compress_level=1)
        rows.append(dict(tier=tier,ms=ms,response=resp))
        print(folder,tier,idx,round(ms),flush=True)
    (folder/"times.json").write_text(json.dumps(rows))
    if not stable or args.switch_only:
        return
    bracketing = []
    values = [-1.5, 0., 1.5]
    for i,t in enumerate(TIERS):
        check(cli.set_camera(focal_length_mm=lens*(1+.04*i)))
        observe(cli,cli.render_nvidia(t,**common))
        frames, times = {}, {}
        for k in (("ref","fast") if i%2==0 else ("fast","ref")):
            start=time.perf_counter()
            if k=="ref":
                images=[]
                for value in values:
                    req=dict(op="probe_full", mode="cycles_opt", output_format="shm", nvidia_tier=t,
                             quality_mode="strict_1px" if t=="strict" else "near_lossless",
                             cache_frame=False,value=value,**common)
                    images.append(observe(cli,cli._call(req)))
            else:
                images=observe(cli,cli.render_exposures(values,tier=t,**common))
            times[k]=(time.perf_counter()-start)*1000
            frames[k]=images
        results=[]
        for j in range(len(values)):
            data=compare(folder,f"ev_{t}_{j}",frames["ref"][j],frames["fast"][j])
            metrics=data["metrics"]
            data["passed"]=accepted(metrics,evaluate_quality_tiers(metrics))[t]
            results.append(data)
        changed=[int(np.any(a!=b,axis=2).sum()) for a,b in zip(frames["fast"],frames["fast"][1:])]
        bracketing.append(dict(tier=t,times=times,results=results,changed=changed))
        (folder/"ev.json").write_text(json.dumps(bracketing))
        print("EV",t,times,[r["passed"] for r in results],changed,flush=True)
    if not args.reverse:
        score_pairs(args.out)
    (folder/"spatial.json").write_text(json.dumps(spatial(cli,False)))


def run(args):
    order = [True] if args.ue or args.spatial_only else ([True,False] if args.reverse else [False,True])
    for stable in order:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",args.port))
        folder=args.out/("new" if stable else "old")
        proc=launch(args) if args.ue else blender(args,folder,stable)
        cli=AgentRenderClient(port=args.port, timeout=30)
        ready=False
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError("Startup failed")
                try:
                    check(cli.ping())
                    ready=True
                    break
                except OSError:
                    time.sleep(.25)
            if not ready:
                raise TimeoutError("Startup timed out")
            if args.ue or args.spatial_only:
                (args.out/"spatial.json").write_text(json.dumps(spatial(cli,bool(args.ue))))
                return
            measure(cli,args,stable,folder)
        finally:
            if ready and proc.poll() is None:
                cli.timeout = 5
                try:
                    cli.shutdown()
                except OSError:
                    proc.terminate()
            elif proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if args.reverse or args.switch_only:
        score_pairs(args.out)


def score_pairs(folder):
    rows=[]
    for k in ("new","old"):
        rows.append(json.loads((folder/k/"times.json").read_text()))
    report=[]
    for i,(new,old) in enumerate(zip(*rows)):
        t=new["tier"]
        assert old["tier"]==t
        m=compute_image_metrics(str(folder/"new"/f"{i}.png"),str(folder/"old"/f"{i}.png"))
        report.append(dict(tier=t,old=old["ms"],new=new["ms"],warmup=i<2,
                           passed=accepted(m,evaluate_quality_tiers(m))[t],metrics=m))
    (folder/"pairs.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--port",type=int,default=20197)
    ap.add_argument("--width",type=int,default=640)
    ap.add_argument("--height",type=int,default=360)
    ap.add_argument("--samples",type=int,default=4)
    ap.add_argument("--reverse",action="store_true")
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--switch-only",action="store_true")
    mode.add_argument("--spatial-only",action="store_true")
    ap.add_argument("--ue")
    run(ap.parse_args())
