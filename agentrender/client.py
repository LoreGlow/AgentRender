"""
AgentRender v4.0 Python Client SDK
==================================
Thread-safe high-level agent-facing SDK with `strict` (physically unbiased) vs
`fast` (bounded-approximation) quality modes, Metal Hardware RT preview routing,
and synchronized client/server cache state tracking.
"""
import json
from pathlib import Path
import os
import socket
import sys
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .router import AgenticTierRouter, RenderIntent, SceneSessionState


def _blender_thread_budget():
    """Avoid host-wide CPU oversubscription in Linux GPU rendering containers."""
    override = os.environ.get("AR_BLENDER_THREADS")
    if override is not None:
        try:
            value = int(override)
        except ValueError as exc:
            raise ValueError("AR_BLENDER_THREADS must be a positive integer") from exc
        if value <= 0:
            raise ValueError("AR_BLENDER_THREADS must be a positive integer")
        return value
    if sys.platform != "linux":
        return None
    try:
        available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max" and int(quota) > 0 and int(period) > 0:
            available = min(available, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0 and period > 0:
                available = min(available, max(1, quota // period))
        except (OSError, ValueError):
            pass
    # The matched NVIDIA benchmark uses 16 threads; larger CPU pools hurt latency.
    return max(1, min(16, available))


class AgentRenderClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 9912, timeout: float = 180.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.router = AgenticTierRouter()
        self.state = SceneSessionState()
        self._lock = threading.RLock()
        self._sock: Optional[socket.socket] = None
        self._recv_buf: bytearray = bytearray()

    def _close_sock(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._recv_buf.clear()

    def _ensure_sock(self) -> socket.socket:
        if self._sock is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            self._sock = sock
            self._recv_buf.clear()
        else:
            self._sock.settimeout(self.timeout)
        return self._sock

    def __del__(self) -> None:
        self._close_sock()

    @classmethod
    def connect_or_spawn(
        cls,
        scene_path: Optional[str] = None,
        port: int = 9912,
        out_dir: str = "./agentrender_outputs",
        blender_bin: Optional[str] = None,
        ue_editor_bin: Optional[str] = None,
        ue_map: Optional[str] = None,
        ue_hwrt: bool = False,
        startup_timeout: float = 60.0,
        auto_compact: bool = True,
    ) -> Tuple["AgentRenderClient", Optional[subprocess.Popen]]:
        """Connect to an active daemon or spawn a persistent headless GPU daemon (Blender OR Unreal Engine 5.x)."""
        from .platform_utils import resolve_blender_bin, resolve_ue_bin
        blender_bin = resolve_blender_bin(blender_bin)
        ue_editor_bin = resolve_ue_bin(ue_editor_bin)
        cli = cls(port=port)
        try:
            if cli.ping().get("ok"):
                if scene_path and not scene_path.lower().endswith(".uproject"):
                    cli.load_scene(scene_path, auto_compact=auto_compact)
                return cli, None
        except Exception:
            pass

        if scene_path and scene_path.lower().endswith(".uproject"):
            ue_daemon_script = os.path.join(os.path.dirname(__file__), "backends", "ue_daemon.py")
            cmd = [ue_editor_bin, os.path.abspath(scene_path)]
            if ue_map:
                cmd.append(ue_map)
            if ue_hwrt:
                cmd.append("-dpcvars=r.SkinCache.CompileShaders=1,r.RayTracing=1,r.PathTracing=1,r.Lumen.HardwareRayTracing=1")
            cmd.extend([
                f"-ExecCmds=py {ue_daemon_script}",
                "-RenderOffScreen",
                "-unattended",
                "-nopause",
                "-nosplash",
                "-nosound",
            ])
            env = os.environ.copy()
            env["AR_UE_HOST"] = "127.0.0.1"
            env["AR_UE_PORT"] = str(port)
            env["AR_UE_OUT_DIR"] = os.path.abspath(out_dir)
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t0 = time.time()
            while time.time() - t0 < startup_timeout:
                try:
                    if cli.ping().get("ok"):
                        return cli, proc
                except Exception:
                    time.sleep(0.4)
            proc.kill()
            raise RuntimeError("Timed out spawning AgentRender Unreal Engine 5 GPU daemon.")

        daemon_script = os.path.join(os.path.dirname(__file__), "backends", "blender_daemon.py")
        cmd = [blender_bin, "-b"]
        if scene_path and scene_path.lower().endswith(".blend"):
            cmd.append(scene_path)
        thread_budget = _blender_thread_budget()
        if thread_budget is not None:
            cmd.extend(["-t", str(thread_budget)])
        cmd.extend(["-P", daemon_script, "--", "--port", str(port), "--out", os.path.abspath(out_dir)])
        if scene_path and not scene_path.lower().endswith(".blend"):
            cmd.extend(["--load", os.path.abspath(scene_path)])
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while time.time() - t0 < startup_timeout:
            try:
                if cli.ping().get("ok"):
                    if scene_path and scene_path.lower().endswith(".blend") and auto_compact:
                        cli.compact_static_graph()
                    return cli, proc
            except Exception:
                time.sleep(0.25)
        proc.kill()
        raise RuntimeError("Timed out spawning AgentRender GPU daemon.")

    def _call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        wire = (json.dumps(payload) + "\n").encode("utf-8")
        with self._lock:
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    sock = self._ensure_sock()
                    sock.sendall(wire)
                    while True:
                        nl = self._recv_buf.find(b"\n")
                        if nl != -1:
                            line = bytes(self._recv_buf[:nl])
                            del self._recv_buf[: nl + 1]
                            if payload.get("op") == "shutdown":
                                self._close_sock()
                            return json.loads(line.decode("utf-8").strip())
                        chunk = sock.recv(65536)
                        if not chunk:
                            if self._recv_buf:
                                line = bytes(self._recv_buf)
                                self._close_sock()
                                return json.loads(line.decode("utf-8").strip())
                            raise ConnectionResetError("Daemon closed TCP connection")
                        self._recv_buf.extend(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
                    last_exc = exc
                    self._close_sock()
                    if attempt == 0 and payload.get("op") not in ("shutdown", "transform_many"):
                        continue
                    raise
            raise last_exc or RuntimeError("TCP RPC failed")

    def load_scene(self, path: str, auto_compact: bool = True, auto_frame_camera: bool = True) -> Dict[str, Any]:
        with self._lock:
            self.state = SceneSessionState()
            return self._call({
                "op": "load_scene",
                "path": os.path.abspath(path),
                "auto_compact": auto_compact,
                "auto_frame_camera": auto_frame_camera,
            })

    def restore_static_graph(self) -> Dict[str, Any]:
        return self._call({"op": "restore_static_graph"})

    def inspect_scene(self, max_objects: int = 40) -> Dict[str, Any]:
        return self._call({"op": "inspect_scene", "max_objects": max_objects})

    def ping(self) -> Dict[str, Any]:
        return self._call({"op": "ping"})

    @staticmethod
    def _shm_layout(resp):
        shm_name = resp.get("shm_name")
        if not shm_name:
            raise ValueError("Response does not contain 'shm_name'.")
        w, h = map(int, str(resp["res"]).split("x"))
        if not (0<w<=16384 and 0<h<=16384):
            raise ValueError("Invalid SHM dimensions")
        mode = resp.get("mode")
        batch = mode in ("view_batch", "static_batch", "animation_batch", "exposure_batch")
        frames = resp.get("frames") if batch else 1
        if type(frames) is not int or not 1 <= frames <= 8 or (mode == "static_batch" and frames != 4):
            raise ValueError("Unexpected frame count")
        if mode in ("view_batch", "animation_batch", "exposure_batch") and w * h * frames * 4 > 128 * 1024 * 1024:
            raise ValueError("View batch too large")
        shape = (frames, h, w, 4) if batch else (h, w, 4)
        return shm_name, shape

    @staticmethod
    def _open_shm_readonly(shm_name):
        name = shm_name.removeprefix("/")
        if not name or "/" in name or name in (".", ".."):
            raise ValueError("Invalid POSIX shared memory name")
        return os.open("/dev/shm/" + name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)

    @staticmethod
    def map_shm_frame(resp: Dict[str, Any]):
        """Borrow Linux RGBA8 pixels until the next daemon write. Copy for durable storage."""
        import math
        import mmap
        import numpy as np

        if sys.platform != "linux":
            raise RuntimeError("Use read_shm_frame for a portable copy")
        name, shape = AgentRenderClient._shm_layout(resp)
        length = math.prod(shape)
        fd = AgentRenderClient._open_shm_readonly(name)
        try:
            if os.fstat(fd).st_size < length:
                raise RuntimeError("Truncated shared frame")
            mapping = mmap.mmap(fd, length, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        # The array retains the mmap and cannot write into the daemon's ROI base.
        return np.frombuffer(mapping, dtype=np.uint8).reshape(shape)

    @staticmethod
    def read_shm_frame(resp: Dict[str, Any], out=None):
        """Copy an RGBA8 SHM frame into a new or reusable contiguous array."""
        from multiprocessing import shared_memory
        import numpy as np

        shm_name, shape = AgentRenderClient._shm_layout(resp)
        if out is None:
            out = np.empty(shape, dtype=np.uint8)
        if (not isinstance(out,np.ndarray) or out.shape != shape or
                out.dtype != np.uint8 or not out.flags.c_contiguous or not out.flags.writeable):
            raise ValueError("Expected a writable contiguous RGBA8 array at the frame resolution")
        if sys.platform == "linux":
            fd = AgentRenderClient._open_shm_readonly(shm_name)
            with os.fdopen(fd, "rb", buffering=0) as stream:
                if stream.readinto(out) != out.nbytes:
                    raise RuntimeError("Truncated shared frame")
            return out
        shm = shared_memory.SharedMemory(name=shm_name)
        try:
            np.copyto(out, np.frombuffer(shm.buf[:out.nbytes], dtype=np.uint8).reshape(shape))
        finally:
            shm.close()
        return out

    def lock_static_bvh(self, prefixes: Optional[List[str]] = None) -> Dict[str, Any]:
        req: Dict[str, Any] = {"op": "lock_static_bvh"}
        if prefixes:
            req["prefixes"] = prefixes
        return self._call(req)

    def compact_static_graph(self, protected: Optional[List[str]] = None, allow_mesh_merge: bool = False, max_polys: int = 2500) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "op": "compact_static_graph",
            "allow_mesh_merge": allow_mesh_merge,
            "max_polys": max_polys,
        }
        if protected:
            req["protected"] = protected
        return self._call(req)

    def move(self, obj: str, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Dict[str, Any]:
        with self._lock:
            self.state.dirty_objects.add(obj)
            return self._call({"op": "move", "obj": obj, "dx": dx, "dy": dy, "dz": dz})

    def transform_many(self, edits):
        """Place objects without observing intermediate states. Next render is full.

        Input is prevalidated. Engine errors after execution starts may leave a
        partial edit. Never retry a relative transform automatically.
        """
        from .layout import validate_transforms
        validate_transforms(edits)
        with self._lock:
            self.state.has_cached_frame = False
            self.state.dirty_objects.update(edit["obj"] for edit in edits)
            return self._call({"op": "transform_many", "edits": edits})

    def transform(
        self,
        obj: str,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        location: Optional[List[float]] = None,
        rotation_deg: Optional[List[float]] = None,
        scale: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self.state.dirty_objects.add(obj)
            return self._call({
                "op": "transform",
                "obj": obj,
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "location": location,
                "rotation_deg": rotation_deg,
                "scale": scale,
            })

    def set_material(self, obj: str, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            resp = self._call({"op": "set_material", "obj": obj, **kwargs})
            if resp.get("ok"):
                for ao in resp.get("affected_objects", [obj]):
                    self.state.dirty_objects.add(ao)
            return resp

    def set_camera(self, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            self.state.camera_dirty = True
            return self._call({"op": "set_camera", **kwargs})

    def set_film_transparent(self, transparent: bool = True) -> Dict[str, Any]:
        with self._lock:
            self.state.global_light_dirty = True
            return self._call({"op": "set_film_transparent", "transparent": transparent})

    def set_light(
        self,
        obj: str,
        energy: Optional[float] = None,
        color: Optional[List[float]] = None,
        location: Optional[List[float]] = None,
        is_global: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            # Any light edit changes global illumination & cast shadows across the scene
            self.state.global_light_dirty = True
            req: Dict[str, Any] = {"op": "light", "obj": obj}
            if energy is not None:
                req["energy"] = energy
            if color is not None:
                req["color"] = color
            if location is not None:
                req["location"] = location
            return self._call(req)

    def verify_spatial_many(self, checks):
        """Return the same ordered checks as verify_spatial in one scene snapshot."""
        from .layout import validate_checks
        return self._call({"op": "verify_spatial_many", "checks": validate_checks(checks)})

    def verify_spatial(self, obj: str, support: Optional[str] = None) -> Dict[str, Any]:
        req: Dict[str, Any] = {"op": "semantic_verify", "obj": obj}
        if support:
            req["support"] = support
        return self._call(req)

    def render_auto(
        self,
        intent: RenderIntent,
        frame: int = 1,
        w: int = 960,
        h: int = 540,
        samples: int = 16,
        out: Optional[str] = None,
        pad: float = 0.04,
        obj: Optional[str] = None,
        support: Optional[str] = None,
        quality_mode: Optional[str] = None,
        preview_backend: str = "metal_rt",
        output_format: str = "png",
        full_frame_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Automatically route to the fastest valid tier for the agent's intent across 3 quality modes:
          - `quality_mode="strict_1px"`: Mode 1 (<=1 pixel diff across entire image; no ROI approximation).
          - `quality_mode="near_lossless"` (alias `"strict"`, default): Mode 2 (un-diluted Changed-Region >=35 dB).
          - `quality_mode="fast_ai"` (alias `"fast"`): Mode 3 (high-speed AI exploration / adaptive sampling / Lanczos3).
          - `full_frame_only=True`: disable ROI reuse and internal resolution scaling.
        """
        with self._lock:
            if not isinstance(full_frame_only, bool):
                raise ValueError("full_frame_only must be a boolean")
            if output_format not in ("png", "shm", "memory"):
                raise ValueError("output_format must be png, shm, or memory")
            if quality_mode is None:
                if intent == RenderIntent.LOCAL_EDIT and self.state.cached_quality_mode in ("strict_1px", "near_lossless", "fast_ai", "strict", "fast"):
                    eff_qmode = self.state.cached_quality_mode
                else:
                    eff_qmode = "near_lossless"
            else:
                eff_qmode = str(quality_mode).strip().lower()

            prefer_rt = (str(preview_backend).strip().lower() == "metal_rt")
            decision = self.router.route(
                intent,
                self.state,
                target_res=(int(w), int(h)),
                target_frame=int(frame),
                quality_mode=eff_qmode,
                target_samples=int(samples),
                prefer_metal_rt=prefer_rt,
            )

            if full_frame_only and decision.tier == "cycles_roi":
                decision.tier = "cycles_opt"
                decision.reason = "Full-frame output requested; cached pixels are not reused."

            if decision.tier == "semantic":
                if not obj:
                    raise ValueError("SPATIAL_VERIFY intent requires `obj`.")
                resp = self.verify_spatial(obj, support=support)
                resp["routed_tier"] = decision.tier
                resp["routing_reason"] = decision.reason
                return resp

            req: Dict[str, Any] = {
                "op": "render",
                "mode": decision.tier,
                "quality_mode": eff_qmode,
                "output_format": str(output_format).strip().lower(),
                "frame": int(frame),
                "w": int(w),
                "h": int(h),
                "samples": int(samples),
                "pad": float(pad),
                "output_format": output_format,
            }
            if full_frame_only:
                req["native_res_only"] = True
            if out:
                req["out"] = out
            if decision.tier == "cycles_roi":
                req["objs"] = sorted(self.state.dirty_objects)
            if decision.tier in ("cycles_opt", "cycles_roi"):
                req["guard_local_edit"] = True

            resp = self._call(req)
            actual_tier = resp.get("mode", decision.tier)
            resp["routed_tier"] = actual_tier
            resp["routing_reason"] = (
                f"{decision.reason} [Server promoted to full: {resp.get('promotion_reason')}]"
                if resp.get("roi_promoted_to_full")
                else decision.reason
            )

            if resp.get("ok") and decision.update_cache:
                self.state.has_cached_frame = True
                self.state.cached_res = (int(w), int(h))
                self.state.cached_frame = int(frame)
                self.state.cached_quality_mode = eff_qmode
                self.state.cached_samples = int(samples)
                self.state.camera_dirty = False
                self.state.global_light_dirty = False
                self.state.dirty_objects.clear()
                if "area_fraction" in resp:
                    self.state.last_roi_area_frac = float(resp["area_fraction"])
            return resp

    def render_nvidia(self, tier: str, *, local_edit=False, engine="blender",
                      w=1920, h=1080, samples=64, output_format="shm", out=None,
                      roi_policy=None, patch_samples=None):
        """Request a profile, never a quality certificate. UE always recaptures the full view."""
        if tier not in ("strict", "balanced", "relaxed"):
            raise ValueError("Invalid tier")
        if output_format not in ("png", "shm"):
            raise ValueError("Expected png or shm")
        kw = dict(w=w, h=h, samples=samples, output_format=output_format,
                  quality_mode="strict_1px" if tier == "strict" else "near_lossless")
        if out:
            kw["out"] = out
        if engine == "blender":
            from .nvidia_profiles import EditProfile
            kw["nvidia_tier"] = tier
            if roi_policy is not None:
                kw["nvidia_roi_policy"] = roi_policy
            if patch_samples is not None:
                kw["nvidia_patch_samples"] = patch_samples
            EditProfile.parse(kw, samples)
        elif engine == "ue":
            if roi_policy is not None or patch_samples is not None:
                raise ValueError("UE only supports full capture in these profiles")
        else:
            raise ValueError("Expected blender or ue")
        roi = engine == "blender" and local_edit and tier != "strict"
        return self.render_explicit("cycles_roi" if roi else "cycles_opt", **kw)

    def configure_static_capture(self, profile="off", *, tier="balanced", w=1920, h=1080, warmup=32):
        """Configure the UE daemon for a static view. Reset before edits or animation."""
        return self._call(dict(op="static_capture",profile=profile,tier=tier,w=w,h=h,
                               warmup=0 if profile=="off" else warmup))

    def render_exposures(self, exposures, *, tier="balanced", w=1280, h=720, samples=16,
                         motion_blur=False):
        """Blender only. Render one scene-linear image and apply native display exposures."""
        from .layout import validate_exposures
        req = dict(op="exposure_batch", exposures=exposures, tier=tier, w=w, h=h,
                   samples=samples, motion_blur=motion_blur)
        validate_exposures(req)
        with self._lock:
            self.state.has_cached_frame = False
            return self._call(req)

    def render_animation_batch(self, frame_start, frames, *, tier="balanced", w=1280, h=720,
                               samples=16, motion_blur=False):
        """Render 1–8 consecutive Cycles frames into shared memory, without interpolation."""
        from .layout import validate_animation
        req = dict(op="animation_batch", frame_start=frame_start, frames=frames, tier=tier,
                   w=w, h=h, samples=samples, motion_blur=motion_blur)
        validate_animation(req)
        with self._lock:
            self.state.has_cached_frame = False
            return self._call(req)

    def render_views(self, views, *, w=1920, h=1080):
        """UE native Tier0 views at one scene time. Rotation is pitch, yaw, roll in degrees."""
        from .ue_views import validate_views
        validate_views(views, w, h)
        return self._call(dict(op="view_batch", views=views, w=w, h=h))

    def render_static_batch(self, tier, *, w=1920, h=1080, readback="dual"):
        """Return four separately captured UE frames in one shared block."""
        if tier not in ("strict", "balanced", "relaxed") or readback not in ("dual", "sync"):
            raise ValueError("Invalid tier or readback")
        return self._call(dict(op="static_batch", tier=tier, w=w, h=h, readback=readback))

    def render_explicit(self, mode: str, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            qmode = str(kwargs.get("quality_mode", "strict")).strip().lower()
            kwargs["quality_mode"] = qmode
            req = {"op": "render", "mode": mode, **kwargs}
            resp = self._call(req)
            if resp.get("ok") and (resp.get("approximate") or resp.get("cached_frame") is False):
                self.state.has_cached_frame = False
                return resp
            if resp.get("ok") and resp.get("mode") in ("cycles_opt", "cycles_strict", "cycles_roi"):
                w = int(kwargs.get("w", 960))
                h = int(kwargs.get("h", 540))
                frame = int(kwargs.get("frame", 1))
                self.state.has_cached_frame = True
                self.state.cached_res = (w, h)
                self.state.cached_frame = frame
                self.state.cached_quality_mode = "strict" if resp.get("mode") == "cycles_strict" else resp.get("quality_mode", qmode)
                self.state.cached_samples = int(kwargs.get("samples", 16))
                self.state.camera_dirty = False
                self.state.global_light_dirty = False
                self.state.dirty_objects.clear()
            return resp

    def render_video(self, mode: str, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            old_timeout = self.timeout
            self.timeout = max(self.timeout, 600.0)
            try:
                return self._call({"op": "render_video", "mode": mode, **kwargs})
            finally:
                self.timeout = old_timeout

    def render_relight_basis(self, w: int = 960, h: int = 540, samples: int = 32, out: str = "relight_basis.png") -> Dict[str, Any]:
        """#2 Capture linear per-light-group AOV basis once for <5 ms mathematically lossless relighting."""
        with self._lock:
            return self._call({"op": "render_relight_basis", "w": w, "h": h, "samples": samples, "out": out})

    def relight_instant(self, weights: Dict[str, Any], exposure_ev: float = 0.0, tonemap: str = "agx", output_format: str = "png", out: str = "relight_out.png") -> Dict[str, Any]:
        """#2 Mathematically lossless linear light-group recomposition (<5 ms, zero re-rendering)."""
        with self._lock:
            return self._call({"op": "relight_instant", "weights": weights, "exposure_ev": exposure_ev, "tonemap": tonemap, "output_format": output_format, "out": out})

    def postprocess_instant(self, **kwargs: Any) -> Dict[str, Any]:
        """#3 Instant Linear HDR + Z-Depth post-process (exposure, white balance, bloom, DoF, ACES/AgX) in <5 ms."""
        with self._lock:
            return self._call({"op": "postprocess_instant", **kwargs})

    def focus_crop(self, obj: str, virtual_w: int = 3840, virtual_h: int = 2160, samples: int = 32, pad: float = 0.02, output_format: str = "png", out: str = "focus_crop.png") -> Dict[str, Any]:
        """#13 VLM Foveated Optical Macro Zoom: 4K-equivalent pixel density inside a compact crop (16x-32x faster)."""
        with self._lock:
            return self._call({"op": "focus_crop", "obj": obj, "virtual_w": virtual_w, "virtual_h": virtual_h, "samples": samples, "pad": pad, "output_format": output_format, "out": out})

    def batch_variants(self, variants: List[Dict[str, Any]], w: int = 960, h: int = 540, samples: int = 16, cols: int = 3, output_format: str = "png", out: str = "batch_variants_atlas.png") -> Dict[str, Any]:
        """#14 Speculative Best-of-N Candidate Exploration -> single VLM Contact Sheet Atlas."""
        with self._lock:
            return self._call({"op": "batch_variants", "variants": variants, "w": w, "h": h, "samples": samples, "cols": cols, "output_format": output_format, "out": out})

    def render_multimodal(self, w: int = 960, h: int = 540, samples: int = 16, out: str = "multimodal_rgb.png") -> Dict[str, Any]:
        """#12 Single-pass zero-copy SHM multi-modal tensor pack (RGB + Metric Depth + Normal + Instance Mask + 3D BBox)."""
        with self._lock:
            return self._call({"op": "render_multimodal", "w": w, "h": h, "samples": samples, "out": out})

    def render_moving_camera_reproj(self, frame_start: int = 1, frame_end: int = 9, keyframe_stride: int = 4, w: int = 960, h: int = 540, samples: int = 24, out_dir: str = "moving_cam_reproj") -> Dict[str, Any]:
        """#10 Moving-camera bidirectional keyframe 3D depth reprojection + sparse disocclusion inpainting."""
        with self._lock:
            old_timeout = self.timeout
            self.timeout = max(self.timeout, 600.0)
            try:
                return self._call({"op": "render_moving_camera_reproj", "frame_start": frame_start, "frame_end": frame_end, "keyframe_stride": keyframe_stride, "w": w, "h": h, "samples": samples, "out_dir": out_dir})
            finally:
                self.timeout = old_timeout

    def render_adaptive_full(self, w: int = 1920, h: int = 1080, samples: int = 64, pilot_samples: int = 8, err_threshold: float = 0.065, max_tiles: int = 3, output_format: str = "png", out: str = "adaptive_full.png") -> Dict[str, Any]:
        """Route 1: Full-frame Two-Pass Warp-Coherent Variance-Adaptive Path Tracing (zero cache dependence)."""
        with self._lock:
            return self._call({
                "op": "render_adaptive_full", "w": w, "h": h, "samples": samples,
                "pilot_samples": pilot_samples, "err_threshold": err_threshold,
                "max_tiles": max_tiles, "output_format": output_format, "out": out,
            })

    def shutdown(self) -> Dict[str, Any]:
        return self._call({"op": "shutdown"})
