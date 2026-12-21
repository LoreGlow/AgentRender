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


def handle_mcp_line(client: AgentRenderClient, raw_line: str) -> Optional[Dict[str, Any]]:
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
        result = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            if "name" not in params:
                raise ValueError("Missing 'name' in tools/call params.")
            out = dispatch_tool_call(client, str(params["name"]), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(out)}]}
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
) -> None:
    client = AgentRenderClient(host=host, port=port)
    inp = in_stream or sys.stdin
    outp = out_stream or sys.stdout
    for raw_line in inp:
        resp = handle_mcp_line(client, raw_line)
        if resp is not None:
            outp.write(json.dumps(resp) + "\n")
            outp.flush()
