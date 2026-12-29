#!/usr/bin/env python3
"""Official Archvis UE/NVIDIA benchmark; paired captures share one editor tick."""

import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentrender.client import AgentRenderClient
from PIL import Image
import numpy as np

BASE = Path(os.environ.get("AR_UE_BASE", ROOT.parent / "UnrealEngine"))
DEFAULT_OUT = ROOT / "benchmark_suite/results/ue_nvidia"

BOOTSTRAP = r"""
import ctypes, runpy, time, unreal
module=runpy.run_path(DAEMON_PATH)
g=module['handle_request'].__globals__
original=g['handle_request']

def handle(req):
    if req.get('op')=='benchmark_camera':
        original({'op':'ping'})
        world=g['_get_world']().get_name()
        try:
            location,rotation=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_level_viewport_camera_info()
            source='official editor viewport'
        except Exception:
            location,rotation=unreal.EditorLevelLibrary.get_level_viewport_camera_info()
            source='official editor viewport (legacy API)'
        if world=='Interior_Lightmass':
            location=unreal.Vector(.957489,838.992676,98.156097)
            rotation=unreal.Rotator(pitch=0,yaw=89.561661,roll=0)
            source='official saved Interior editor view (shared room geometry)'
        g['STATE']['cam_loc']=(float(location.x),float(location.y),float(location.z))
        g['STATE']['cam_rot']=(float(rotation.pitch),float(rotation.yaw),float(rotation.roll))
        g['STATE']['fov_h_deg']=75
        g['STATE']['global_dirty']=True
        g['_sync_camera_transform']()
        if world=='Exterior':
            g['STATE']['exposure_shutter']=0.0
            g['STATE']['exposure_ev100']=15.0
            g['STATE']['exposure_bias']=0.0
        g['_apply_calibrated_post_process'](g['STATE']['cap_actor'].capture_component2d)
        g['STATE']['full_cap_pool'].clear()
        g['STATE']['roi_cap_pool'].clear()
        return {'ok':True,'exposure_ev100':g['STATE'].get('exposure_ev100',1.0),'exposure_shutter':g['STATE'].get('exposure_shutter'),'exposure_fstop':g['STATE'].get('exposure_fstop'),'source':source,'loc':list(g['STATE']['cam_loc']),'rot':list(g['STATE']['cam_rot']),'fov':75}
    if req.get('op')=='transfer_pair':
        import os
        w,h=1920,1080
        state=g['STATE']
        old=state['cam_loc'],state['cam_rot'],state['fov_h_deg']
        plugin=unreal.AgentRenderBPLibrary
        view=req['view']
        native=g['_safe_resolve_output_path'](req['tag']+'_native.png')
        fast=g['_safe_resolve_output_path'](req['tag']+'_plugin.png')
        try:
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=view['location'],view['rotation'],view['fov']
            start=time.perf_counter()
            comp=g['_get_or_create_full_capture'](w,h,0)
            if not plugin.capture_scene_and_wait(comp):
                raise RuntimeError("Could not synchronize capture")
            capture=1000*(time.perf_counter()-start)
            times={}
            for name in (['plugin','native'] if req['plugin_first'] else ['native','plugin']):
                start=time.perf_counter()
                if name=='native':
                    unreal.RenderingLibrary.export_render_target(g['_get_world'](),comp.texture_target,
                                                                  os.path.dirname(native),os.path.basename(native))
                    g['_verify_output'](native,w,h)
                else:
                    buf=g['_get_shm_rgba8_view'](w,h)
                    if not plugin.read_render_target_to_ptr(comp.texture_target,ctypes.addressof(buf.buf),w*h*4,True):
                        raise RuntimeError("Plugin readback failed")
                    g['ACCEL'].save_png_rgba8(fast,buf)
                    g['_verify_output'](fast,w,h)
                times[name]=1000*(time.perf_counter()-start)
        finally:
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=old
            g['_get_or_create_full_capture'](w,h,0)
        return dict(ok=True,reference=native,fast=fast,capture_ms=capture,export_ms=times)
    if req.get('op')=='view_reference':
        # Independent reference captures. Native PNG, same-target control, then fresh serial SHM-style readbacks.
        import os
        w,h=1920,1080
        root=os.environ["AR_UE_OUT_DIR"]
        size=w*h*4
        storage=(ctypes.c_ubyte*(3*size))()
        ptr=ctypes.addressof(storage)
        state=g['STATE']
        old=state['cam_loc'],state['cam_rot'],state['fov_h_deg']
        plugin=unreal.AgentRenderBPLibrary
        def prepare(v):
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=v['location'],v['rotation'],v['fov']
            return g['_get_or_create_full_capture'](w,h,0)
        paths=[];controls=[];elapsed=0.
        if len(req['views']) != 3:
            raise ValueError("Expected three views")
        try:
            for j,v in enumerate(req['views']):
                path=os.path.join(root,req["tag"]+"_native"+str(j)+".png")
                start=time.perf_counter()
                comp=prepare(v)
                comp.capture_scene()
                unreal.RenderingLibrary.export_render_target(g['_get_world'](),comp.texture_target,root,os.path.basename(path))
                g['_verify_output'](path,w,h)
                elapsed+=time.perf_counter()-start
                paths.append(path)
                if not plugin.read_render_target_to_ptr(comp.texture_target,ptr,size,True):
                    raise RuntimeError("Control readback failed")
                raw=path+".rgba"
                with open(raw,'wb') as f:f.write(memoryview(storage).cast('B')[:size])
                controls.append(raw)
            start=time.perf_counter()
            for j,v in enumerate(req['views']):
                if not plugin.capture_and_read_to_ptr(prepare(v),ptr+size*j,size,True):
                    raise RuntimeError("Serial capture failed")
            serial=time.perf_counter()-start
            # A second native export isolates the variability of the engine itself.
            repeats=[]
            for j,v in enumerate(req['views']):
                comp=prepare(v)
                comp.capture_scene()
                path=os.path.join(root,req['tag']+'_repeat'+str(j)+'.png')
                unreal.RenderingLibrary.export_render_target(g['_get_world'](),comp.texture_target,root,os.path.basename(path))
                g['_verify_output'](path,w,h)
                repeats.append(path)
        finally:
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=old
            g['_get_or_create_full_capture'](w,h,0)
        return dict(ok=True,paths=paths,controls=controls,repeats=repeats,ms=1000*elapsed,serial_ms=1000*serial)
    if req.get('op')=='warm_profile':
        original({'op':'static_capture','profile':'off'})
        g['_set_deterministic_1px_cvars'](req['det'])
        comp=g['_get_or_create_full_capture'](1920,1080,3 if req['det'] else 0)
        for i in range(32):
            if not unreal.AgentRenderBPLibrary.capture_scene_and_wait(comp):
                raise RuntimeError("Warmup capture failed")
        return {'ok':True}
    if req.get('op')=='benchmark_pair':
        results=[handle(render) if render.get('op')=='view_reference' else original(render) for render in req['renders']]
        return {'ok':all(r.get('ok') for r in results),'results':results}
    return original(req)
g['handle_request']=handle
unreal.log('UE_LINUX_BENCHMARK: paired capture handler ready')
"""


def make_views(camera, i):
    views = []
    for j in range(3):
        x, y, z = camera["loc"]
        p, yaw, roll = camera["rot"]
        t = 3 * i + j
        views.append(dict(location=[x + 2 * t, y + j, z + t / 2],
                          rotation=[p - j, yaw - 25 + 5 * j + 2 * i, roll], fov=65 + 5 * j))
    return views


def benchmark_transfer(call, camera, name, repeats):
    """PNG to PNG, one common GPU capture plus separately timed export branches."""
    rows = []
    for i in range(repeats + 2):
        for j, view in enumerate(make_views(camera, i)):
            first = bool((3 * i + j) % 2)
            result = call(dict(op="transfer_pair", view=view, tag=f"{name}_{i}_{j}", plugin_first=first))
            if i < 2:
                continue
            with Image.open(result["reference"]) as ref, Image.open(result["fast"]) as fast:
                pixels = np.asarray(ref.convert("RGBA"), dtype=np.int16)
                delta = np.abs(pixels - np.asarray(fast.convert("RGBA"), dtype=np.int16))
            rows.append(dict(scene=name, batch=i, index=j, view=view, plugin_first=first,
                             max_rgba=int(delta.max()), native_std=float(pixels[:, :, :3].std()), **result))
        print(name, i, len(rows), flush=True)
    return rows


def benchmark_views(call, cli, camera, name, out, repeats):
    """Native Tier0. Compare new captures in order and verify a separate transfer control."""
    host = np.empty((3, 1080, 1920, 4), np.uint8)
    rows = []
    for i in range(repeats + 2):
        views = make_views(camera, i)
        tag = f"{name}_{i}"
        ref = dict(op="view_reference", views=views, tag=tag)
        fast = dict(op="view_batch", views=views, w=1920, h=1080)
        results = call(dict(op="benchmark_pair", renders=[fast, ref] if i % 2 else [ref, fast]))["results"]
        a, b = results if i % 2 else results[::-1]
        start = time.perf_counter()
        cli.read_shm_frame(a, out=host)
        copy_ms = 1000 * (time.perf_counter() - start)
        if i < 2:
            continue
        for j in range(3):
            path = out / f"{tag}_opt{j}.png"
            Image.fromarray(host[j]).save(path, compress_level=0)
            rows.append(dict(scene=name, batch=i, index=j, view=views[j], fast=str(path),
                             reference=b["paths"][j], control=b["controls"][j], repeat=b["repeats"][j],
                             fast_batch_ms=a["ms"] + copy_ms, native_batch_ms=b["ms"],
                             serial_batch_ms=b["serial_ms"] + copy_ms, copy_ms=copy_ms))
        print(tag, a["ms"] + copy_ms, b["ms"], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--maps", nargs="+", default=["Interior", "Interior_Lightmass"])
    ap.add_argument("--port", type=int, default=9987)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--settled", action="store_true", help="Compare strict dual and synchronous readback with extended warmup")
    ap.add_argument("--transfer", action="store_true", help="PNG export from one synchronized render target")
    ap.add_argument("--views", action="store_true", help="Native multiview capture without temporal overrides")
    args = ap.parse_args()
    maps = [m if m.startswith(("/Engine/", "/Game/")) else "/Game/ArchvisProject/Levels/" + m
            for m in args.maps]
    if len({Path(m).name for m in maps}) != len(maps):
        ap.error("Map basenames must be distinct")
    if args.transfer and (args.views or args.settled or args.batch):
        ap.error("Use --transfer on its own")
    if args.views and (args.settled or args.batch):
        ap.error("Use --views without the static options")
    if args.settled:
        args.batch = True
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        if any(out.iterdir()):
            raise ValueError("Select a new output directory for UE")
        os.chown(out, 65534, 65534)
    bootstrap = out / "ue_bootstrap.py"
    bootstrap.write_text(
        BOOTSTRAP.replace("DAEMON_PATH", repr(str(ROOT / "agentrender/backends/ue_daemon.py")))
    )
    project = BASE / "projects/OfficialArchvis/OfficialArchvis.uproject"
    rows = []
    meta = {}

    def save():
        (out / "timing.json").write_text(json.dumps(rows, indent=1))
        (out / "setup.json").write_text(json.dumps(meta, indent=1))

    def call(req):
        r = cli._call(req)
        if not r.get("ok"):
            raise RuntimeError(json.dumps(r))
        return r

    def render(mode, name, fmt="png", quality=None, det=False):
        req = {"op": "render", "mode": mode, "w": 1920, "h": 1080, "out": name, "output_format": fmt}
        if quality:
            req["quality_mode"] = quality
        if det:
            req["deterministic_1px"] = True
        return req

    env = os.environ.copy()
    env.update(
        AR_UE_HOST="127.0.0.1",
        AR_UE_PORT=str(args.port),
        AR_UE_OUT_DIR=str(out),
        AGENTRENDER_ACCEL="cuda",
        AR_CUDA_PNG_COMPRESSION="0",
    )
    cmd = [
        str(BASE / "launch_editor.sh"),
        str(project),
        maps[0],
        "-vulkan",
        "-RenderOffscreen",
        "-unattended",
        "-nosound",
        "-nosplash",
        "-NoLiveCoding",
        "-ExecCmds=py " + str(bootstrap),
        "-abslog=" + str(out / "editor.log"),
    ]
    proc = None
    log = None
    cli = AgentRenderClient(port=args.port, timeout=180)
    try:
        log = (out / "stdout.log").open("w")
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = time.monotonic()
        while time.monotonic() - start < 900:
            if proc.poll() is not None:
                raise RuntimeError("Editor exited " + str(proc.returncode) + "; see stdout.log")
            try:
                ping = cli.ping()
                if ping.get("ok"):
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("Editor startup timeout (900s)")
        meta["ping"] = ping
        if not ping.get("cpp_zerocopy") or ping.get("accelerator") != "cuda":
            raise RuntimeError(str(ping))
        print("READY", ping, flush=True)
        candidates = []
        for det in (False, True):
            q = "strict_1px" if det else "near_lossless"
            for profile in ("fixed", "static"):
                for fmt in ("shm", "png"):
                    candidates.append((profile + "_" + q + "_" + fmt, "cycles_opt", fmt, q, profile))
                candidates.append((profile + "_" + q + "_repeat", "ue_baseline", "png", q, profile))
        copybuf = bytearray(1920 * 1080 * 4)
        if args.batch:
            host = np.empty((4, 1080, 1920, 4), np.uint8)
        for mi, map_path in enumerate(maps):
            map_name = Path(map_path).name
            if mi:
                call({"op": "load_scene", "path": map_path})
            camera = call({"op": "benchmark_camera"})
            meta[map_name] = dict(camera=camera, ping=cli.ping())
            if meta[map_name]["ping"]["world"] != map_name:
                raise RuntimeError("Unexpected loaded world")
            print(map_name, camera, flush=True)
            time.sleep(2)
            if args.transfer:
                rows.extend(benchmark_transfer(call, camera, map_name, args.repeats))
                save()
                continue
            if args.views:
                rows.extend(benchmark_views(call, cli, camera, map_name, out, args.repeats))
                save()
                continue
            if args.batch:
                plans = [("strict", "dual"), ("strict", "sync")] if args.settled else [("strict", "dual"), ("balanced", "dual")]
                for tier, readback in plans:
                    name = "settled_" + readback if args.settled else "batch_" + tier
                    det = tier == "strict"
                    setup = cli.configure_static_capture("static", tier=tier, warmup=128 if args.settled else 32)
                    if not setup.get("ok"):
                        raise RuntimeError(setup)
                    if args.settled:
                        for _ in range(32):
                            call(dict(op="static_batch", w=1920, h=1080, tier=tier))
                    for i in range(args.repeats + 2):
                        pre = f"{map_name}_{name}_{i}"
                        br = [render("ue_baseline", pre + f"_b{j}.png", det=det) for j in range(4)]
                        ar = dict(op="static_batch", w=1920, h=1080, tier=tier, readback=readback)
                        reqs = [ar] + br if i % 2 else br + [ar]
                        result = call(dict(op="benchmark_pair", renders=reqs))["results"]
                        if i % 2:
                            a, bs = result[0], result[1:]
                        else:
                            a, bs = result[-1], result[:-1]
                        t = time.perf_counter()
                        cli.read_shm_frame(a, out=host)
                        a["copy_ms"] = (time.perf_counter() - t) * 1000
                        ams = (a["ms"] + a["copy_ms"]) / 4
                        bms = sum(b["ms"] for b in bs) / 4
                        for j, b in enumerate(bs):
                            apath = out / (pre + f"_a{j}.png")
                            Image.fromarray(host[j]).save(apath, compress_level=0)
                            if i >= 2:
                                rows.append(
                                    dict(
                                        scene=map_name,
                                        label=name,
                                        batch=i,
                                        phase=j,
                                        b=dict(file=b["path"], resp=b, wall_ms=bms),
                                        a=dict(file=str(apath), resp=a, wall_ms=ams),
                                        before=None,
                                    )
                                )
                        save()
                        print(pre, bms, ams, flush=True)
                    call(dict(op="static_capture", profile="off"))
                continue
            for name, mode, fmt, q, fixed in candidates:
                det = q == "strict_1px"
                if fmt == "shm":
                    call(dict(op="warm_profile", det=det))
                    try:
                        call(dict(op="static_capture", profile=fixed))
                    except RuntimeError as exc:
                        print("ERROR", exc, flush=True)
                        raise

                for i in range(args.repeats + 2):
                    pre = f"{map_name}_{name}_{i}"
                    br = render("ue_baseline", pre + "_b.png", det=det)
                    ar = render(mode, pre + "_a.png", fmt, q, det)
                    response = call({"op": "benchmark_pair", "renders": [ar, br] if i % 2 else [br, ar]})[
                        "results"
                    ]
                    b, a = response[::-1] if i % 2 else response
                    apath = out / ar["out"]
                    if fmt == "shm":
                        t = time.perf_counter()
                        with (Path("/dev/shm") / a["shm_name"].lstrip("/")).open("rb", buffering=0) as f:
                            if f.readinto(copybuf) != len(copybuf):
                                raise RuntimeError("short SHM")
                        raw = copybuf
                        a["copy_ms"] = (time.perf_counter() - t) * 1000
                        Image.frombytes("RGBA", (1920, 1080), bytes(raw)).save(apath, compress_level=0)
                    if i < 2:
                        continue
                    rows.append(
                        dict(
                            scene=map_name,
                            label=name,
                            b=dict(file=b["path"], resp=b, wall_ms=b["ms"]),
                            a=dict(file=str(apath), resp=a, wall_ms=a["ms"] + a.get("copy_ms", 0)),
                            before=None,
                        )
                    )
                    save()
                    print(pre, b["ms"], a["ms"], flush=True)
            call(dict(op="static_capture", profile="off"))
    finally:
        if proc:
            try:
                cli.shutdown()
                proc.wait(timeout=30)
            except Exception:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        if log:
            log.close()


if __name__ == "__main__":
    main()
