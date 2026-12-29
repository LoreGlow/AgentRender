"""
AgentRender v4.0 — Model Context Protocol (MCP) Stdio Server
============================================================
Hardened JSON-RPC 2.0 stdio server for Claude Code, Cursor, Antigravity,
Windsurf, Cline, Zed, and Gemini CLI (gracefully handles malformed JSON
with -32700 Parse error and invalid payloads with -32600 Invalid Request).
"""
import json
import sys
from typing import Any, Dict, Optional, TextIO

from . import __version__
from .client import AgentRenderClient
from .harnesses import CANONICAL_TOOLS, dispatch_tool_call

TOOLS = CANONICAL_TOOLS


def dispatch_tool(client: AgentRenderClient, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return dispatch_tool_call(client, name, args)


def _build_tool(build_config):
    from .build_pipeline import config
    return {
        "name": "manage_local_build",
        "description": ("Manage trusted, pinned local builds. Plan first. Start is asynchronous. "
                        "Poll status until ready, then activate. Rollback restores default selection."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": list(config(build_config))},
                "action": {"type": "string", "enum": ["plan", "start", "status", "activate", "rollback"]},
            },
            "required": ["target", "action"], "additionalProperties": False,
        },
    }


def handle_mcp_line(client: AgentRenderClient, raw_line: str, build_config=None) -> Optional[Dict[str, Any]]:
    line = raw_line.strip()
    if not line:
        return None
    try:
        req = json.loads(line)
    except json.JSONDecodeError as exc:
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": f"Parse error: {exc.msg}"},
        }

    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "agentrender-mcp", "version": __version__},
            "capabilities": {"tools": {}},
        }
    elif method == "tools/list":
        try:
            result = {"tools": TOOLS + ([_build_tool(build_config)] if build_config else [])}
        except (OSError, ValueError, TypeError) as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}
    elif method == "tools/call":
        try:
            if "name" not in params:
                raise ValueError("Missing 'name' in tools/call params.")
            if build_config and params["name"] == "manage_local_build":
                from .build_pipeline import build
                args = params.get("arguments")
                schema = _build_tool(build_config)["inputSchema"]["properties"]
                if (not isinstance(args, dict) or set(args) != set(schema)
                        or any(args[k] not in spec["enum"] for k, spec in schema.items())):
                    raise ValueError("Expected only an allowed action and configured target")
                out = build(args["action"], args["target"], build_config)
            else:
                out = dispatch_tool_call(client, str(params["name"]), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(out)}]}
            if params["name"] == "manage_local_build" and not out["ok"]:
                result["isError"] = True
        except Exception as e:
            result = {
                "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(e)})}],
                "isError": True,
            }
    elif method in ("notifications/initialized", "notifications/cancelled"):
        return None
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def serve_stdio(
    host: str = "127.0.0.1",
    port: int = 9912,
    in_stream: Optional[TextIO] = None,
    out_stream: Optional[TextIO] = None,
    build_config=None,
) -> None:
    if build_config:
        _build_tool(build_config)
    client = AgentRenderClient(host=host, port=port)
    inp = in_stream or sys.stdin
    outp = out_stream or sys.stdout
    for raw_line in inp:
        resp = handle_mcp_line(client, raw_line, build_config)
        if resp is not None:
            outp.write(json.dumps(resp) + "\n")
            outp.flush()
