"""
AgentRender v4.0 Python Client SDK
==================================
Thread-safe high-level agent-facing SDK with `strict` (physically unbiased) vs
`fast` (bounded-approximation) quality modes, Metal Hardware RT preview routing,
and synchronized client/server cache state tracking.
"""
import json
import os
import socket
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .router import AgenticTierRouter, RenderIntent, SceneSessionState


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
                    if attempt == 0 and payload.get("op") != "shutdown":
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
    def read_shm_frame(resp: Dict[str, Any]):
        """Zero-copy read of a POSIX SharedMemory RGBA8 frame published by UE5 daemon (`output_format='shm'`)."""
        from multiprocessing import shared_memory
        import numpy as np

        shm_name = resp.get("shm_name")
        if not shm_name:
            raise ValueError("Response does not contain 'shm_name'.")
        w, h = map(int, str(resp["res"]).split("x"))
        shm = shared_memory.SharedMemory(name=shm_name)
        try:
            arr = np.frombuffer(shm.buf[: w * h * 4], dtype=np.uint8).reshape((h, w, 4)).copy()
        finally:
            shm.close()
        return arr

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
    ) -> Dict[str, Any]:
        """
        Automatically route to the fastest valid tier for the agent's intent across 3 quality modes:
          - `quality_mode="strict_1px"`: Mode 1 (<=1 pixel diff across entire image; no ROI approximation).
          - `quality_mode="near_lossless"` (alias `"strict"`, default): Mode 2 (un-diluted Changed-Region >=35 dB).
          - `quality_mode="fast_ai"` (alias `"fast"`): Mode 3 (high-speed AI exploration / adaptive sampling / Lanczos3).
        """
        with self._lock:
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
            }
            if out:
                req["out"] = out
            if decision.tier == "cycles_roi":
                req["objs"] = sorted(self.state.dirty_objects)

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

    def render_explicit(self, mode: str, **kwargs: Any) -> Dict[str, Any]:
        with self._lock:
            qmode = str(kwargs.get("quality_mode", "strict")).strip().lower()
            kwargs["quality_mode"] = qmode
            req = {"op": "render", "mode": mode, **kwargs}
            resp = self._call(req)
            if resp.get("ok") and resp.get("mode") in ("cycles_opt", "cycles_strict", "cycles_roi"):
                w = int(kwargs.get("w", 960))
                h = int(kwargs.get("h", 540))
                frame = int(kwargs.get("frame", 1))
                self.state.has_cached_frame = True
                self.state.cached_res = (w, h)
                self.state.cached_frame = frame
                self.state.cached_quality_mode = "strict" if resp.get("mode") == "cycles_strict" else qmode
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
