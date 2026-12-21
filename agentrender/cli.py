"""
AgentRender v2.0 CLI (`agentrender`)
====================================
Commands:
  - agentrender serve          : Start persistent GPU daemon on ANY 3D file (.blend/.glb/.gltf/.usd/.usdz/.fbx/.obj/.ply/.stl)
  - agentrender mcp            : Start standard 12-tool MCP stdio server (Claude Code, Cursor, Antigravity, Gemini CLI, Windsurf)
  - agentrender api            : Start multi-threaded HTTP REST API server (LangChain, Dify, Coze, n8n, AutoGen, CrewAI, vLLM)
  - agentrender harness-config : Print ready-to-paste config for any AI Harness
  - agentrender ue-profile     : Generate AI-optimized Draft/Final Unreal Engine 5.8/5.9 INI profile
"""
import argparse
import os
import subprocess
import sys

from .backends.ue_adapter import UEBackendConfig, UnrealEngineAdapter
from .harnesses import generate_harness_config, run_http_api_server
from .mcp_server import serve_stdio


def cmd_mcp(args):
    serve_stdio(host=args.host, port=args.port)


def cmd_api(args):
    run_http_api_server(
        daemon_host=args.daemon_host,
        daemon_port=args.daemon_port,
        http_host=args.host,
        http_port=args.port,
    )


def cmd_harness_config(args):
    print(generate_harness_config(args.target, daemon_port=args.daemon_port, http_port=args.http_port))


def cmd_serve(args):
    scene_path = args.scene or args.blend
    if scene_path and scene_path.lower().endswith(".uproject"):
        ue_script = os.path.join(os.path.dirname(__file__), "backends", "ue_daemon.py")
        cmd = [args.ue_editor, os.path.abspath(scene_path)]
        if args.ue_map:
            cmd.append(args.ue_map)
        cmd.extend([
            f"-ExecCmds=py {ue_script}",
            "-RenderOffScreen",
            "-unattended",
            "-nopause",
            "-nosplash",
            "-nosound",
        ])
        env = os.environ.copy()
        env["AR_UE_HOST"] = args.host
        env["AR_UE_PORT"] = str(args.port)
        env["AR_UE_OUT_DIR"] = os.path.abspath(args.out)
        print("Launching AgentRender UE5 Persistent Offscreen GPU Daemon:", " ".join(cmd))
        sys.exit(subprocess.call(cmd, env=env))

    daemon_script = os.path.join(os.path.dirname(__file__), "backends", "blender_daemon.py")
    cmd = [args.blender, "-b"]
    if scene_path and scene_path.lower().endswith(".blend"):
        cmd.append(scene_path)
    cmd.extend(["-P", daemon_script, "--", "--host", args.host, "--port", str(args.port), "--out", args.out])
    if scene_path and not scene_path.lower().endswith(".blend"):
        cmd.extend(["--load", scene_path])
    print("Launching AgentRender Universal GPU Daemon:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


def cmd_ue_profile(args):
    adapter = UnrealEngineAdapter(UEBackendConfig(editor_bin=args.editor, uproject_path=args.uproject, mcp_port=args.mcp_port))
    path = adapter.write_renderer_profile(args.profile)
    print(f"Wrote UE5 {args.profile} profile -> {path}")


def main():
    p = argparse.ArgumentParser(prog="agentrender", description="Universal AI-Native Multi-Tier & Metal GPU 3D Rendering Engine")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("serve", help="Start persistent headless GPU daemon on any 3D scene (.blend/.uproject/.glb/.usd/.fbx/.obj/...)")
    ps.add_argument("--scene", help="Path to 3D scene/project (.blend, .uproject, .glb, .gltf, .usd, .usdz, .fbx, .obj, .ply, .stl)")
    ps.add_argument("--blend", help="Alias for --scene (.blend)")
    ps.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender", help="Blender executable")
    ps.add_argument("--ue-editor", default="/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor", help="UnrealEditor executable")
    ps.add_argument("--ue-map", default=None, help="UE5 map asset path (e.g. /Game/RelicShrine/RelicShrineMap)")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=9912)
    ps.add_argument("--out", default="./agentrender_outputs")
    ps.set_defaults(func=cmd_serve)

    pm = sub.add_parser("mcp", help="Run standard 12-tool MCP stdio server for Claude Code, Cursor, Antigravity, Gemini CLI")
    pm.add_argument("--host", default="127.0.0.1")
    pm.add_argument("--port", type=int, default=9912)
    pm.set_defaults(func=cmd_mcp)

    pa = sub.add_parser("api", help="Run HTTP REST microservice for LangChain, Dify, Coze, n8n, AutoGen, CrewAI, vLLM")
    pa.add_argument("--host", default="127.0.0.1")
    pa.add_argument("--port", type=int, default=8090)
    pa.add_argument("--daemon-host", default="127.0.0.1")
    pa.add_argument("--daemon-port", type=int, default=9912)
    pa.set_defaults(func=cmd_api)

    ph = sub.add_parser("harness-config", help="Generate ready-to-paste tool config for any AI Agent Harness")
    ph.add_argument(
        "--target",
        required=True,
        choices=["claude-code", "cursor", "antigravity", "gemini-cli", "windsurf", "cline", "openai", "anthropic", "gemini", "http"],
    )
    ph.add_argument("--daemon-port", type=int, default=9912)
    ph.add_argument("--http-port", type=int, default=8090)
    ph.set_defaults(func=cmd_harness_config)

    pu = sub.add_parser("ue-profile", help="Generate AI-optimized Draft/Final Unreal Engine 5.8/5.9 INI profile")
    pu.add_argument("--uproject", required=True, help="Path to .uproject file")
    pu.add_argument("--editor", default="/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor")
    pu.add_argument("--profile", choices=["draft", "final"], default="draft")
    pu.add_argument("--mcp-port", type=int, default=8000)
    pu.set_defaults(func=cmd_ue_profile)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
