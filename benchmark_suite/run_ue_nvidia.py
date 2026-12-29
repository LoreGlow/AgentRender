#!/usr/bin/env python3
"""UE/NVIDIA capture benchmarks with separate shared-target and independent controls."""

import argparse, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("AR_BENCH_PACKAGE") or Path(__file__).resolve().parents[1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_suite.ue_protocol import compare_setups, reference_cameras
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
    if req.get('op') == 'benchmark_identity':
        import os
        loaded = {line.split(None, 5)[5].strip() for line in open('/proc/self/maps')
                  if 'libagentrender_cuda.so' in line or 'libUnrealEditor-AgentRenderUE5.so' in line}
        return dict(ok=True, nonce=RUN_NONCE, modules=sorted(loaded))
    if req.get('op')=='benchmark_camera':
        original({'op':'ping'})
        world=g['_get_world']().get_name()
        try:
            location,rotation=unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_level_viewport_camera_info()
            source='official editor viewport'
        except Exception:
            location,rotation=unreal.EditorLevelLibrary.get_level_viewport_camera_info()
            source='official editor viewport (legacy API)'
        if req.get('archvis') == 'Interior_Lightmass':
            location=unreal.Vector(.957489,838.992676,98.156097)
            rotation=unreal.Rotator(pitch=0,yaw=89.561661,roll=0)
            source='official saved Interior editor view (shared room geometry)'
        g['STATE']['cam_loc']=(float(location.x),float(location.y),float(location.z))
        g['STATE']['cam_rot']=(float(rotation.pitch),float(rotation.yaw),float(rotation.roll))
        g['STATE']['fov_h_deg']=75
        replay=req.get('reference_camera')
        if replay:
            source='replayed reference'
            g['STATE'].update(cam_loc=tuple(replay['loc']),cam_rot=tuple(replay['rot']),fov_h_deg=replay['fov'])
        g['STATE']['global_dirty']=True
        g['_sync_camera_transform']()
        if replay:
            for key in ('exposure_shutter','exposure_fstop','exposure_ev100','exposure_bias'):
                g['STATE'][key]=replay[key]
        elif req.get('archvis') == 'Exterior':
            g['STATE']['exposure_shutter']=0.0
            g['STATE']['exposure_ev100']=15.0
            g['STATE']['exposure_bias']=0.0
        g['_apply_calibrated_post_process'](g['STATE']['cap_actor'].capture_component2d)
        g['STATE']['full_cap_pool'].clear()
        g['STATE']['roi_cap_pool'].clear()
        state=g['STATE']
        shutter=state.get('exposure_shutter',0.0)
        return dict(ok=True, source=source, loc=list(state['cam_loc']), rot=list(state['cam_rot']),
                    fov=state['fov_h_deg'], exposure_shutter=shutter,
                    exposure_fstop=state.get('exposure_fstop',4.0),
                    exposure_bias=0.0 if shutter > 0 else state.get('exposure_bias',-2.2),
                    exposure_ev100=state.get('exposure_ev100',1.0))
    if req.get('op') == 'surface':
        import os, hashlib
        cvar='r.Vulkan.ARSurfaceReadback'
        get=unreal.SystemLibrary.get_console_variable_int_value
        def set_mode(val):
            unreal.SystemLibrary.execute_console_command(g['_get_world'](),cvar+' '+str(val))
            if get(cvar)!=val:
                raise RuntimeError('Vulkan module not active')
        state=g['STATE']
        view=req['view']
        state['cam_loc'],state['cam_rot'],state['fov_h_deg']=view['location'],view['rotation'],view['fov']
        w,h=req['res']
        comp=g['_get_or_create_full_capture'](w,h,0)
        api=unreal.AgentRenderBPLibrary
        linear=req['linear']
        x,y,rw,rh=req['region']
        n=rw*rh*(16 if linear else 4)
        buf=ctypes.create_string_buffer(n)
        def read():
            ok=api.read_native_region(comp.texture_target,x,y,rw,rh,linear,ctypes.addressof(buf),n)
            if not ok:
                raise RuntimeError('Invalid readback')
        modes=req['modes']
        results=[]
        old=get(cvar)
        try:
            if req['capture']:
                for mode in modes:
                    set_mode(mode)
                    t=time.perf_counter()
                    comp.capture_scene()
                    read()
                    elapsed=(time.perf_counter()-t)*1000
                    shot=buf.raw
                    set_mode(0)
                    read()
                    results.append([mode,elapsed,shot==buf.raw,hashlib.sha256(shot).hexdigest()])
            else:
                if not api.capture_scene_and_wait(comp):
                    raise RuntimeError('Capture failed')
                set_mode(0)
                read()
                shot=buf.raw
                fingerprint=hashlib.sha256(shot).hexdigest()
                for mode in modes:
                    set_mode(mode)
                    t=time.perf_counter()
                    read()
                    elapsed=(time.perf_counter()-t)*1000
                    results.append([mode,elapsed,shot==buf.raw,fingerprint])
            if len(set(shot[::max(1,n//1000+1)]))<3:
                raise RuntimeError('Blank reference')
            return dict(ok=True,results=results,loaded=sorted({s.split()[-1] for s in open('/proc/self/maps') if 'libUnrealEditor-VulkanRHI.so' in s}))
        finally:
            set_mode(old)
    if req.get('op')=='transfer_pair':
        import os
        w,h=1920,1080
        state=g['STATE']
        old=state['cam_loc'],state['cam_rot'],state['fov_h_deg']
        plugin=unreal.AgentRenderBPLibrary
        view=req['view']
        native=g['_safe_resolve_output_path'](req['tag']+'_native.png')
        fast=g['_safe_resolve_output_path'](req['tag']+'_plugin.png')
        legacy=os.environ.get('AR_BENCH_LEGACY_CUDA')
        previous=None
        if legacy:
            previous=g['_safe_resolve_output_path'](req['tag']+'_previous.png')
            old_lib=ctypes.CDLL(legacy)
            old_save=old_lib.ar_cuda_save
            old_save.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_uint,ctypes.c_uint]
            old_save.restype=ctypes.c_int
        try:
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=view['location'],view['rotation'],view['fov']
            start=time.perf_counter()
            comp=g['_get_or_create_full_capture'](w,h,0)
            if not plugin.capture_scene_and_wait(comp):
                raise RuntimeError("Could not synchronize capture")
            capture=1000*(time.perf_counter()-start)
            times={}
            order=['plugin','native'] if req['plugin_first'] else ['native','plugin']
            if legacy:
                order.insert(req['ordinal']%3,'previous')
            for name in order:
                start=time.perf_counter()
                if name=='native':
                    unreal.RenderingLibrary.export_render_target(g['_get_world'](),comp.texture_target,
                                                                  os.path.dirname(native),os.path.basename(native))
                    g['_verify_output'](native,w,h)
                else:
                    buf=g['_get_shm_rgba8_view'](w,h)
                    if not plugin.read_render_target_to_ptr(comp.texture_target,ctypes.addressof(buf.buf),w*h*4,True):
                        raise RuntimeError("Plugin readback failed")
                    if name=='previous':
                        if old_save(os.fsencode(previous),ctypes.addressof(buf.buf),w,h):
                            raise RuntimeError("Previous encoder failed")
                        g['_verify_output'](previous,w,h)
                    else:
                        g['ACCEL'].save_png_rgba8(fast,buf)
                        g['_verify_output'](fast,w,h)
                times[name]=1000*(time.perf_counter()-start)
        finally:
            state['cam_loc'],state['cam_rot'],state['fov_h_deg']=old
            g['_get_or_create_full_capture'](w,h,0)
        return dict(ok=True,reference=native,fast=fast,previous=previous,capture_ms=capture,export_ms=times)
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
        if req.get('pin_static'):
            unreal.AgentRenderBPLibrary.set_still_sample_index(comp, True)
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
            result = call(dict(op="transfer_pair", view=view, tag=f"{name}_{i}_{j}", plugin_first=first, ordinal=i*3+j))
            if i < 2:
                continue
            with Image.open(result["reference"]) as ref, Image.open(result["fast"]) as fast:
                pixels = np.asarray(ref.convert("RGBA"), dtype=np.int16)
                delta = np.abs(pixels - np.asarray(fast.convert("RGBA"), dtype=np.int16))
            result["sizes"] = {key: Path(result[key]).stat().st_size for key in ("fast","reference","previous")
                               if result.get(key)}
            if result.get("previous"):
                with Image.open(result["previous"]) as old:
                    result["previous_delta"] = int(np.abs(pixels-np.asarray(old.convert("RGBA"), dtype=np.int16)).max())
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
    ap.add_argument("--project", type=Path, help="Local project with the matching plugin installed")
    ap.add_argument("--reference-setup", type=Path, help="Replay matching audit cameras and exposure")
    ap.add_argument("--audit", action="store_true",
                    help="Collect separate same-target exports and independent native repeat controls")
    ap.add_argument("--independent", action="store_true", help="Grade fresh full frames and native repeats")
    ap.add_argument("--pin-static", action="store_true", help="Experimental fixed time for a dedicated static editor session")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--settled", action="store_true", help="Compare strict dual and synchronous readback with extended warmup")
    ap.add_argument("--transfer", action="store_true", help="PNG export from one synchronized render target")
    ap.add_argument("--views", action="store_true", help="Native multiview capture without temporal overrides")
    ap.add_argument("--vulkan", action="store_true", help="Local Vulkan module and benchmark-only plugin required")
    ap.add_argument("--previous-cuda", type=Path, help="Optional local encoder for paired PNG comparisons")
    ap.add_argument("--compression", choices=["0", "1"], help="Defaults to 1 for --audit and --vulkan, 0 otherwise")
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats must be positive")
    if args.audit:
        if args.pin_static or args.independent or args.repeats < 6 or args.repeats % 2:
            ap.error("Use --audit on its own with an even --repeats >= 6")
        args.independent = True
    if args.vulkan and (args.views or args.settled or args.batch or args.transfer or args.independent):
        ap.error("Use --vulkan on its own")
    if args.previous_cuda and not (args.vulkan or args.transfer):
        ap.error("Use --previous-cuda only with --vulkan or --transfer")
    if args.compression is None:
        args.compression = "1" if args.vulkan or args.audit else "0"
    if args.vulkan and args.repeats < 2:
        ap.error("Use at least two repetitions with --vulkan")
    maps = [m if m.startswith(("/Engine/", "/Game/")) else "/Game/ArchvisProject/Levels/" + m
            for m in args.maps]
    if len({Path(m).name for m in maps}) != len(maps):
        ap.error("Map basenames must be distinct")
    protocol = dict(compression=args.compression, repeats=args.repeats,
                    pin_static=args.pin_static, maps=maps, audit=args.audit)
    replay = {}
    if args.reference_setup:
        reference = json.loads(args.reference_setup.read_text())
        replay = reference_cameras(reference, protocol)
    if args.pin_static and not args.independent:
        ap.error("--pin-static requires --independent")
    if args.independent and (args.views or args.settled or args.batch or args.transfer):
        ap.error("Use --independent on its own")
    if args.transfer and (args.views or args.settled or args.batch):
        ap.error("Use --transfer on its own")
    if args.views and (args.settled or args.batch):
        ap.error("Use --views without the static options")
    if args.settled:
        args.batch = True
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Select a new output directory for UE")
    if os.geteuid() == 0:
        os.chown(out, 65534, 65534)
    nonce = os.urandom(16).hex()
    bootstrap = out / "ue_bootstrap.py"
    bootstrap.write_text(
        BOOTSTRAP.replace("RUN_NONCE", repr(nonce)).replace("DAEMON_PATH", repr(str(ROOT / "agentrender/backends/ue_daemon.py")))
    )
    project = args.project.resolve() if args.project else BASE / "projects/OfficialArchvis/OfficialArchvis.uproject"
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
        AR_CUDA_PNG_COMPRESSION=args.compression,
    )
    env.pop("AR_BENCH_LEGACY_CUDA", None)
    if args.previous_cuda:
        env["AR_BENCH_LEGACY_CUDA"] = str(args.previous_cuda.resolve(strict=True))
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
    owned = False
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
        identity = call({"op": "benchmark_identity"})
        if identity.get("nonce") != nonce:
            raise RuntimeError("Port already in use by another editor")
        owned = True
        meta["ping"] = ping
        meta["protocol"] = protocol
        if args.independent:
            paths = [Path(name).resolve(strict=True) for name in identity["modules"]]
            if len(paths) != 2 or len({p.name for p in paths}) != 2:
                raise RuntimeError(f"Expected one loaded CUDA library and one UE plugin: {paths}")
            meta["modules"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
            if env.get("AR_CUDA_LIB") and Path(env["AR_CUDA_LIB"]).resolve() not in paths:
                raise RuntimeError("Unexpected CUDA library")
            if args.audit:
                expected = project.parent/"Plugins/AgentRenderUE5/Binaries/Linux/libUnrealEditor-AgentRenderUE5.so"
                if expected.resolve(strict=True) not in paths:
                    raise RuntimeError("Unexpected UE plugin")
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
            camera = call({"op": "benchmark_camera", "archvis": args.maps[mi],
                           "reference_camera": replay.get(map_name)})
            meta[map_name] = dict(camera=camera, ping=cli.ping())
            if meta[map_name]["ping"]["world"] != map_name:
                raise RuntimeError("Unexpected loaded world")
            if replay and mi == len(maps) - 1:
                compare_setups(reference, meta)
            print(map_name, camera, flush=True)
            time.sleep(2)
            if args.vulkan:
                call(dict(op="warm_profile",det=False))
                for case,w,h,region,linear,capture in [
                   ('linear',1920,1080,[0,0,1920,1080],True,False),
                   ('bgra',1920,1080,[0,0,1920,1080],False,False),
                   ('odd',1279,721,[15,17,1207,651],True,False),
                   ('crop',1920,1080,[700,384,251,233],False,False),
                   ('capture_linear',1920,1080,[0,0,1920,1080],True,True),
                   ('capture_bgra',1920,1080,[0,0,1920,1080],False,True)]:
                    for i in range(args.repeats+4):
                        modes=[0,2] if i%2 else [2,0]
                        result=call(dict(op='surface',view=make_views(camera,i//3)[i%3],res=[w,h],region=region,
                            linear=linear,capture=capture,modes=modes))
                        if not result['loaded'] or not all(t[2] for t in result['results']):
                            raise RuntimeError(str(result))
                        if i>=4:
                            rows.append(dict(scene=map_name,case=case,i=i,**result))
                    save()
                    print(map_name,case,len(rows),flush=True)
                transfer = out/"transfer.json"
                pairs = json.loads(transfer.read_text()) if mi else []
                pairs.extend(benchmark_transfer(call, camera, map_name, args.repeats // 2))
                transfer.write_text(json.dumps(pairs, indent=1))
            if args.audit:
                call(dict(op="warm_profile", det=False))
                pairs = benchmark_transfer(call, camera, map_name, args.repeats // 2)
                transfer = out/"transfer.json"
                previous = json.loads(transfer.read_text()) if mi else []
                transfer.write_text(json.dumps(previous + pairs, indent=1))
            if args.independent or args.vulkan:
                trials = out/"independent.json"
                controls = json.loads(trials.read_text()) if args.vulkan and mi else []
                repeats = args.repeats // 2 if args.vulkan else args.repeats
                for profile, det in (("native", False), ("strict", True)):
                    call(dict(op="warm_profile", det=det, pin_static=args.pin_static))
                    for i in range(repeats + 2):
                        # Anchor in the middle. Each comparison spans one request boundary.
                        order = ("repeat", "base", "opt") if not i % 2 else ("opt", "base", "repeat")
                        row = dict(scene=map_name, profile=profile, i=i, order=order, pin_static=args.pin_static)
                        for key in order:
                            mode = "ue_baseline" if key != "opt" else "cycles_opt"
                            q = "strict_1px" if det else "near_lossless"
                            req = render(mode, f"{map_name}_{profile}_{i}_{key}.png", quality=q, det=det)
                            start = time.perf_counter()
                            response = call(req)
                            row[key] = dict(ms=1000 * (time.perf_counter() - start), resp=response,
                                            started_ns=int(start * 1e9))
                            if Path(response["path"]).resolve(strict=True) != out/req["out"]:
                                raise RuntimeError("Unexpected output path")
                        if i >= 2:
                            if args.vulkan:
                                controls.append(row)
                                trials.write_text(json.dumps(controls, indent=1))
                            else:
                                rows.append(row)
                                save()
                call(dict(op="static_capture", profile="off"))
                continue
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
                    call(dict(op="warm_profile", det=det, pin_static=args.pin_static))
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
                if owned:
                    cli.shutdown()
                elif proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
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
