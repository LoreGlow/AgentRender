"""Run inside Blender with --disable-autoexec. Use a fresh process per checkout and input."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.environ.get("AR_BENCH_PACKAGE") or str(Path(__file__).resolve().parents[1]))
from agentrender.backends import blender_daemon as daemon


def run(folder, w, h, spp, count):
    scene = bpy.context.scene
    folder.mkdir(parents=True, exist_ok=False)
    camera = scene.camera.data
    lens = camera.lens
    opts = dict(w=w, h=h, samples=spp)
    adapter = daemon.ensure_gpu_initialized()
    print("Adapter", adapter, daemon.__file__, flush=True)
    if os.environ.get("AR_BENCH_PACKAGE"):
        if adapter["compute_device_type"] != "OPTIX" or not daemon.NVIDIA_ACC:
            raise RuntimeError("The release comparison requires OptiX and the native CUDA backend")
        if Path(os.environ["AR_BENCH_PACKAGE"]).resolve() not in Path(daemon.__file__).resolve().parents:
            raise RuntimeError("Unexpected SDK import")
    if os.environ.get("AR_EXPECT_CUDA_SHA256"):
        expected = Path(os.environ["AR_CUDA_LIB"]).resolve(strict=True)
        mapped = {Path(line.split(None, 5)[5].strip()).resolve()
                  for line in Path("/proc/self/maps").read_text().splitlines()
                  if "libagentrender_cuda.so" in line}
        if mapped != {expected} or hashlib.sha256(expected.read_bytes()).hexdigest() != os.environ["AR_EXPECT_CUDA_SHA256"]:
            raise RuntimeError("Unexpected CUDA library in Blender")
    objects = daemon.handle_request(dict(op="inspect_scene", max_objects=4096))["objects"]
    targets = [o for o in objects if o["type"] == "MESH" and "ndc" in o]
    targets.sort(key=lambda o: sum((v-.5)**2 for v in o["ndc"][:2]))
    edits = []
    for obj in targets[:count]:
        extent = max(y-x for x, y in zip(obj["bbox"]["min"], obj["bbox"]["max"]))
        edits.append(dict(op="move", obj=obj["name"], dx=max(extent, .001)*.025))

    workload = dict(width=w, height=h, samples=spp,
                    edits_sha256=hashlib.sha256(json.dumps(edits, sort_keys=True).encode()).hexdigest(),
                    camera_lens=float(lens), devices=adapter["active_devices"])

    def signature():
        return [(layer.name, tuple(k for k in dir(layer) if k.startswith("use_pass_")
                                   and getattr(layer, k))) for layer in scene.view_layers]

    original = signature()

    def record(tag, req, edit_ms=0):
        start = time.perf_counter()
        result = daemon.handle_request(req)
        elapsed = 1000*(time.perf_counter()-start)
        if not result.get("ok") or not result.get("shm_name"):
            raise RuntimeError(result)
        if signature() != original:
            raise RuntimeError("Render passes changed")
        row = dict(tag=tag, tier=tier, ms=elapsed, workload=workload,
                   cuda_sha256=os.environ.get("AR_EXPECT_CUDA_SHA256"), edit_ms=edit_ms, edits=len(edits) if edit_ms else 0,
                   mode=result["mode"], reason=result.get("promotion_reason"),
                   omitted=result.get("omitted_passes", 0), phases=result.get("phase_ms"))
        data = np.ndarray((req.get("frames", 1), h, w, 4), np.uint8, buffer=daemon.STATE["shm_block"].buf)
        np.save(folder/(tier+"_"+tag), data)
        with (folder/"trace.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        print("MEASURE", tier, tag, round(edit_ms, 2), round(elapsed, 2), row["omitted"], flush=True)

    tiers = os.environ.get("AR_BENCH_TIERS", "strict,balanced,relaxed").split(",")
    for tier in tiers:
        req = dict(op="render", mode="cycles_opt", output_format="shm", nvidia_tier=tier,
                   quality_mode="strict_1px" if tier == "strict" else "near_lossless", **opts)
        for i, scale in enumerate((1., .96, 1.04, 1.08)):
            camera.lens = lens*scale
            bpy.context.view_layer.update()
            record("view"+str(i), req)
        if edits:
            start = time.perf_counter()
            for command in edits:
                if not daemon.handle_request(command)["ok"]:
                    raise RuntimeError(command)
            edit_ms = 1000*(time.perf_counter()-start)
            record("edit", dict(req, mode="cycles_roi" if tier != "strict" else "cycles_opt"), edit_ms)
    if "relaxed" not in tiers:
        return
    # Give all inputs camera motion, including still assets.
    camera.animation_data_clear()
    for frame, scale in enumerate((1., .96, 1.04), 1):
        camera.lens = lens*scale
        camera.keyframe_insert(data_path="lens", frame=frame)
    record("animation", dict(op="animation_batch", frame_start=1, frames=3, tier=tier, **opts))


if __name__ == "__main__":
    output, *sizes = sys.argv[sys.argv.index("--")+1:]
    try:
        run(Path(output), *map(int, sizes))
    finally:
        daemon.release_frame_shm()
