"""
AgentRender v4.0 — Universal AI Harness & Multi-Protocol Tool Registry
======================================================================
Hardened Multi-Tool Specification & Dispatchers for:
  1. MCP (Model Context Protocol, JSON-RPC 2.0 stdio & HTTP)
  2. OpenAI Function Calling / Responses API (`get_openai_tools()`)
  3. Anthropic Claude Tool Use (`get_anthropic_tools()`)
  4. Google Gemini Function Declarations (`get_gemini_tools()`)
  5. Thread-Safe Session-Isolated REST Microservice (`agentrender api --port 8090`)
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional

from .client import AgentRenderClient
from .router import RenderIntent

CANONICAL_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "inspect_scene",
        "description": "Zero-pixel (<1 ms) semantic inspection of the active 3D scene: returns active & virtualized object counts, camera pose, lights, 3D world bounding boxes, and screen NDC coordinates.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_objects": {"type": "integer", "default": 40, "description": "Max objects to list in detail"}
            },
        },
    },
    {
        "name": "load_scene",
        "description": "Hot-load ANY 3D scene or asset (.blend, .glb, .gltf, .usd, .usda, .usdc, .usdz, .fbx, .obj, .ply, .stl) with automatic camera framing, studio lighting if missing, and reversible Tier-A GPU hardware instancing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to 3D file (.blend/.glb/.gltf/.usd/.usdz/.fbx/.obj/.ply/.stl)"},
                "auto_compact": {"type": "boolean", "default": True},
                "auto_frame_camera": {"type": "boolean", "default": True},
            },
            "required": ["path"],
        },
    },
    {
        "name": "verify_spatial_many",
        "description": "Check bounds, camera visibility, occlusion and optional support gaps for multiple objects in one scene snapshot. No render.",
        "inputSchema": {
            "type": "object",
            "properties": {"checks": {
                "type": "array", "minItems": 1, "maxItems": 512,
                "items": {"type": "object", "required": ["obj"], "additionalProperties": False,
                          "properties": {"obj": {"type": "string"}, "support": {"type": "string"}}},
            }},
            "required": ["checks"],
        },
    },
    {
        "name": "verify_spatial",
        "description": "Zero-pixel (<0.6 ms) 3D raycast spatial grounding, support contact gap, AABB intersection, camera frustum corner ratio, and 3D raycast occlusion check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj": {"type": "string", "description": "Target 3D object name"},
                "support": {"type": "string", "description": "Optional supporting surface/pedestal object name"},
            },
            "required": ["obj"],
        },
    },
    {
        "name": "transform_many",
        "description": "Apply 1–512 ordered transforms in one call before a full render. Use for layouts without intermediate observations. Prevalidated, no rollback on engine failure.",
        "inputSchema": {
            "type": "object",
            "properties": {"edits": {
                "type": "array", "minItems": 1, "maxItems": 512,
                "items": {
                    "type": "object", "required": ["obj"],
                    "properties": {
                        "obj": {"type": "string"},
                        **{key: {"type": "number"} for key in ("dx", "dy", "dz")},
                        **{key: {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
                           for key in ("location", "rotation_deg", "scale")},
                    },
                },
            }},
            "required": ["edits"],
        },
    },
    {
        "name": "transform_object",
        "description": "Translate, rotate (Euler XYZ degrees), or scale any 3D object (automatically de-virtualizing if instanced and capturing pre-move shadow-cone bounds for Delta-Union Dirty-ROI).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj": {"type": "string"},
                "dx": {"type": "number", "default": 0.0},
                "dy": {"type": "number", "default": 0.0},
                "dz": {"type": "number", "default": 0.0},
                "location": {"type": "array", "items": {"type": "number"}, "description": "Optional absolute [x, y, z]"},
                "rotation_deg": {"type": "array", "items": {"type": "number"}, "description": "Optional absolute Euler [rx, ry, rz] in degrees"},
                "scale": {"type": "array", "items": {"type": "number"}, "description": "Optional absolute [sx, sy, sz]"},
            },
            "required": ["obj"],
        },
    },
    {
        "name": "move_object",
        "description": "Alias for incremental 3D object translation (dx, dy, dz in meters) with automatic Delta-Union Dirty-ROI tracking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj": {"type": "string"},
                "dx": {"type": "number", "default": 0.0},
                "dy": {"type": "number", "default": 0.0},
                "dz": {"type": "number", "default": 0.0},
            },
            "required": ["obj"],
        },
    },
    {
        "name": "set_material",
        "description": "Create or update Principled BSDF PBR material properties on a 3D object (Copy-on-Write isolated by default so shared materials on other objects are not unintentionally mutated).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj": {"type": "string"},
                "base_color": {"type": "array", "items": {"type": "number"}, "description": "[R, G, B] in 0..1"},
                "metallic": {"type": "number"},
                "roughness": {"type": "number"},
                "transmission": {"type": "number"},
                "alpha": {"type": "number"},
                "emission_strength": {"type": "number"},
                "affect_shared": {"type": "boolean", "default": False, "description": "If true, mutates shared material across all objects sharing it"},
            },
            "required": ["obj"],
        },
    },
    {
        "name": "set_camera",
        "description": "Update active camera position, auto-aim at a 3D point or target object (`look_at`), focal length (mm), DoF f-stop, or transparent film.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "location": {"type": "array", "items": {"type": "number"}, "description": "[x, y, z]"},
                "look_at": {"description": "Target object name (string) or [x, y, z] coordinates"},
                "focal_length_mm": {"type": "number"},
                "dof_fstop": {"type": "number"},
                "film_transparent": {"type": "boolean"},
            },
        },
    },
    {
        "name": "set_light",
        "description": "Update a 3D light source (energy, RGB color, location) and automatically invalidate global illumination cache.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "obj": {"type": "string"},
                "energy": {"type": "number"},
                "color": {"type": "array", "items": {"type": "number"}, "description": "[R, G, B]"},
                "location": {"type": "array", "items": {"type": "number"}, "description": "[x, y, z]"},
                "is_global": {"type": "boolean", "default": True},
            },
            "required": ["obj"],
        },
    },
    {
        "name": "compact_scene",
        "description": "Run non-destructive, reversible Tier-A GPU hardware instancing (collapses identical multi-user static meshes into Geometry Nodes GPU instancers while preserving original objects reversibly).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "protected": {"type": "array", "items": {"type": "string"}, "description": "Optional object names to keep un-instanced upfront"},
            },
        },
    },
    {
        "name": "render_auto",
        "description": "Route by intent to semantic checks, previews, cached-pixel ROI or persistent Cycles. Strict preserves the sampling and bounce profile; use full_frame_only=true to disable ROI pixel reuse and resolution scaling. Fast enables preview approximations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": ["spatial_verify", "framing_check", "local_edit", "global_edit", "final_render"],
                },
                "quality_mode": {
                    "type": "string",
                    "enum": ["strict", "fast"],
                    "default": "strict",
                },
                "full_frame_only": {"type": "boolean", "default": False,
                                    "description": "With strict quality, render the complete native-resolution frame without ROI pixel reuse."},
                "output_format": {"type": "string", "enum": ["png", "shm", "memory"], "default": "png"},
                "preview_backend": {
                    "type": "string",
                    "enum": ["metal_rt", "workbench"],
                    "default": "metal_rt",
                },
                "frame": {"type": "integer", "default": 1},
                "w": {"type": "integer", "default": 960},
                "h": {"type": "integer", "default": 540},
                "samples": {"type": "integer", "default": 16},
                "obj": {"type": "string"},
                "support": {"type": "string"},
                "out": {"type": "string"},
            },
            "required": ["intent"],
        },
    },
    {
        "name": "render_exposures",
        "description": "Blender NVIDIA only. Render 1–8 display exposures of the current frame in one Cycles pass. Returns a local shared-memory descriptor for the RGBA8 batch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "exposures": {"type": "array", "minItems": 1, "maxItems": 8,
                              "items": {"type": "number", "minimum": -32, "maximum": 32}},
                "tier": {"type": "string", "enum": ["strict", "balanced", "relaxed"]},
                "w": {"type": "integer", "default": 1280},
                "h": {"type": "integer", "default": 720},
                "samples": {"type": "integer", "default": 16},
            },
            "required": ["exposures"],
        },
    },
    {
        "name": "render_hd_still",
        "description": "Render a high-resolution photorealistic still (1080p, 1440p/2.5K, or 4K). Defaults to physically unbiased quality_mode='strict' (100% native resolution & exact samples), with authoritative cache validation before using Dirty-ROI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "w": {"type": "integer", "default": 1920},
                "h": {"type": "integer", "default": 1080},
                "samples": {"type": "integer", "default": 64},
                "frame": {"type": "integer", "default": 1},
                "quality_mode": {
                    "type": "string",
                    "enum": ["strict", "fast"],
                    "default": "strict",
                },
                "use_roi_if_valid": {"type": "boolean", "default": True},
                "out": {"type": "string", "default": "hd_still.png"},
            },
        },
    },
    {
        "name": "render_video",
        "description": "Render an accelerated multi-frame H.264 .mp4 video using exhaustive all-frame motion detection and bounded-memory 2-keyframe sliding-window fusion.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["video_auto", "video_temporal_roi", "video_hybrid_metal", "video_opt"],
                    "default": "video_auto",
                },
                "quality_mode": {
                    "type": "string",
                    "enum": ["strict", "fast"],
                    "default": "fast",
                },
                "frame_start": {"type": "integer", "default": 1},
                "frame_end": {"type": "integer", "default": 24},
                "w": {"type": "integer", "default": 1280},
                "h": {"type": "integer", "default": 720},
                "samples": {"type": "integer", "default": 24},
                "fps": {"type": "integer", "default": 24},
                "prefix": {"type": "string", "default": "agent_clip"},
            },
        },
    },
]


def get_mcp_tools() -> List[Dict[str, Any]]:
    return CANONICAL_TOOLS


def get_openai_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in CANONICAL_TOOLS
    ]


def get_anthropic_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["inputSchema"],
        }
        for t in CANONICAL_TOOLS
    ]


def get_gemini_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["inputSchema"],
        }
        for t in CANONICAL_TOOLS
    ]


def _sanitize_rel_out(val: Any, default_name: Optional[str] = None) -> Optional[str]:
    if val is None:
        return default_name
    s = str(val).strip()
    if not s:
        return default_name
    if "\x00" in s:
        raise ValueError("Output path must not contain NUL bytes.")
    norm = os.path.normpath(s)
    if not os.path.isabs(s) and (norm == ".." or norm.startswith(".." + os.sep)):
        raise ValueError(f"Relative path traversal is not permitted: {s}")
    return s


def dispatch_tool_call(cli: AgentRenderClient, name: str, args: Dict[str, Any], restrict_paths: bool = False) -> Dict[str, Any]:
    """Unified tool execution dispatcher across MCP, OpenAI, Anthropic, Gemini, and HTTP REST."""
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    if restrict_paths:
        for key in ("out", "prefix"):
            if key in args and args[key] is not None:
                s = str(args[key])
                if os.path.isabs(s) or ".." in os.path.normpath(s).split(os.sep):
                    raise ValueError(f"HTTP service restricts '{key}' to relative filenames inside output directory.")

    if name == "inspect_scene":
        return cli.inspect_scene(max_objects=int(args.get("max_objects", 40)))
    if name == "load_scene":
        return cli.load_scene(
            path=str(args["path"]),
            auto_compact=bool(args.get("auto_compact", True)),
            auto_frame_camera=bool(args.get("auto_frame_camera", True)),
        )
    if name == "verify_spatial_many":
        return cli.verify_spatial_many(args["checks"])
    if name == "verify_spatial":
        return cli.verify_spatial(str(args["obj"]), support=args.get("support"))
    if name == "transform_many":
        return cli.transform_many(args["edits"])
    if name in ("move_object", "transform_object"):
        obj = str(args["obj"])
        if any(k in args and args[k] is not None for k in ("location", "rotation_deg", "scale")):
            return cli.transform(
                obj=obj,
                dx=float(args.get("dx", 0.0)),
                dy=float(args.get("dy", 0.0)),
                dz=float(args.get("dz", 0.0)),
                location=args.get("location"),
                rotation_deg=args.get("rotation_deg"),
                scale=args.get("scale"),
            )
        return cli.move(obj, float(args.get("dx", 0.0)), float(args.get("dy", 0.0)), float(args.get("dz", 0.0)))
    if name == "set_material":
        m_args = {k: v for k, v in args.items() if k != "obj"}
        return cli.set_material(str(args["obj"]), **m_args)
    if name == "set_camera":
        return cli.set_camera(**args)
    if name == "set_light":
        return cli.set_light(
            obj=str(args["obj"]),
            energy=float(args["energy"]) if args.get("energy") is not None else None,
            color=args.get("color"),
            location=args.get("location"),
            is_global=bool(args.get("is_global", True)),
        )
    if name == "compact_scene":
        return cli.compact_static_graph(protected=args.get("protected"))
    if name == "render_auto":
        raw_intent = str(args["intent"]).strip().lower()
        return cli.render_auto(
            intent=RenderIntent(raw_intent),
            frame=int(args.get("frame", 1)),
            w=int(args.get("w", 960)),
            h=int(args.get("h", 540)),
            samples=int(args.get("samples", 16)),
            out=_sanitize_rel_out(args.get("out")),
            obj=args.get("obj"),
            support=args.get("support"),
            quality_mode=args.get("quality_mode"),
            preview_backend=str(args.get("preview_backend", "metal_rt")),
            full_frame_only=args.get("full_frame_only", False),
            output_format=str(args.get("output_format", "png")),
        )
    if name == "render_exposures":
        return cli.render_exposures(args["exposures"], tier=args.get("tier", "balanced"),
                                    w=args.get("w", 1280), h=args.get("h", 720),
                                    samples=args.get("samples", 16))
    if name == "render_hd_still":
        w = int(args.get("w", 1920))
        h = int(args.get("h", 1080))
        frame = int(args.get("frame", 1))
        samples = int(args.get("samples", 64))
        qmode = str(args.get("quality_mode", "strict")).strip().lower()
        use_roi = bool(args.get("use_roi_if_valid", True))
        can_try_roi = (
            use_roi
            and cli.state.has_cached_frame
            and len(cli.state.dirty_objects) > 0
            and not cli.state.camera_dirty
            and not cli.state.global_light_dirty
            and cli.state.cached_res == (w, h)
            and cli.state.cached_frame == frame
            and cli.state.cached_quality_mode == qmode
            and cli.state.cached_samples == samples
        )
        mode = "cycles_roi" if can_try_roi else "cycles_opt"
        return cli.render_explicit(
            mode,
            quality_mode=qmode,
            frame=frame,
            w=w,
            h=h,
            samples=samples,
            objs=sorted(cli.state.dirty_objects) if can_try_roi else None,
            out=_sanitize_rel_out(args.get("out"), "hd_still.png"),
        )
    if name == "render_video":
        return cli.render_video(
            mode=str(args.get("mode", "video_auto")),
            quality_mode=str(args.get("quality_mode", "fast")).strip().lower(),
            frame_start=int(args.get("frame_start", 1)),
            frame_end=int(args.get("frame_end", 24)),
            w=int(args.get("w", 1280)),
            h=int(args.get("h", 720)),
            samples=int(args.get("samples", 24)),
            fps=int(args.get("fps", 24)),
            prefix=_sanitize_rel_out(args.get("prefix"), "agent_clip"),
            mux_mp4=True,
        )
    raise ValueError(f"Unknown AgentRender tool: {name}")


def generate_harness_config(target: str, daemon_port: int = 9912, http_port: int = 8090) -> str:
    py = sys.executable
    mcp_entry = {
        "mcpServers": {
            "agentrender": {
                "command": py,
                "args": ["-m", "agentrender.cli", "mcp", "--port", str(daemon_port)],
            }
        }
    }
    if target in ("claude-code", "cursor", "antigravity", "windsurf", "cline", "gemini-cli"):
        return json.dumps(mcp_entry, indent=2)
    if target == "openai":
        return json.dumps(get_openai_tools(), indent=2)
    if target == "anthropic":
        return json.dumps(get_anthropic_tools(), indent=2)
    if target == "gemini":
        return json.dumps(get_gemini_tools(), indent=2)
    if target == "http":
        return json.dumps({
            "openapi_base_url": f"http://127.0.0.1:{http_port}",
            "workspace_mode": "single_user_shared",
            "endpoints": [
                "GET  /v1/health",
                "GET  /v1/tools?format=mcp|openai|anthropic|gemini",
                "POST /v1/tools/call  {\"name\": \"render_auto\", \"arguments\": {...}}",
            ],
        }, indent=2)
    raise ValueError(f"Unsupported target harness: {target}")


def run_http_api_server(
    daemon_host: str = "127.0.0.1",
    daemon_port: int = 9912,
    http_host: str = "127.0.0.1",
    http_port: int = 8090,
    api_token: str = "",
) -> None:
    """
    Thread-safe Single-User Shared-Workspace HTTP REST API Server.
    NOTE: One Blender daemon owns ONE shared 3D scene workspace; concurrent HTTP
    requests from a trusted single user/agent are serialized safely via RLock.
    For multi-user isolation, spawn one dedicated daemon (`--port` + `--out`) per user.
    """
    max_body_bytes = 1_048_576
    daemon_exec_lock = threading.RLock()
    shared_cli = AgentRenderClient(host=daemon_host, port=daemon_port)

    class Handler(BaseHTTPRequestHandler):
        def _check_auth(self) -> bool:
            if not api_token:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {api_token}":
                return True
            self._send_json(401, {"ok": False, "error": "Unauthorized"})
            return False

        def _send_json(self, code: int, payload: Any) -> None:
            body = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path.startswith("/v1/health"):
                try:
                    with daemon_exec_lock:
                        p = shared_cli.ping()
                    self._send_json(200, {"ok": True, "workspace_mode": "single_user_shared", "daemon": p})
                except Exception as e:
                    self._send_json(503, {"ok": False, "error": str(e)})
                return
            if self.path.startswith("/v1/tools"):
                if "format=openai" in self.path:
                    self._send_json(200, {"tools": get_openai_tools()})
                elif "format=anthropic" in self.path:
                    self._send_json(200, {"tools": get_anthropic_tools()})
                elif "format=gemini" in self.path:
                    self._send_json(200, {"tools": get_gemini_tools()})
                else:
                    self._send_json(200, {"tools": get_mcp_tools()})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/v1/tools/call":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                    return
                if length < 0 or length > max_body_bytes:
                    self._send_json(413, {"ok": False, "error": f"Payload exceeds {max_body_bytes} bytes limit"})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                    if not isinstance(req, dict) or "name" not in req:
                        raise ValueError("Request body must be a JSON object with 'name'.")
                    with daemon_exec_lock:
                        res = dispatch_tool_call(
                            shared_cli,
                            str(req["name"]),
                            req.get("arguments") or {},
                            restrict_paths=(str(req["name"]) != "load_scene"),
                        )
                    self._send_json(200, {"ok": True, "workspace_mode": "single_user_shared", "result": res})
                except Exception as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

    srv = ThreadingHTTPServer((http_host, http_port), Handler)
    print(f"[AgentRender:HTTP-API v4.0] Single-User Shared Workspace on http://{http_host}:{http_port} -> Daemon {daemon_host}:{daemon_port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
