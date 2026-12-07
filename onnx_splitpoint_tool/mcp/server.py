"""MCP server over stdio (newline-delimited JSON-RPC 2.0), standard library only.

Register in Claude Code (from the repository root, with the tool's Python)::

    claude mcp add onnx-splitpoint -- /path/to/.venv/bin/python -m onnx_splitpoint_tool.mcp

stdout carries protocol messages only; logs go to stderr.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping, TextIO

from .jobs import JobStore
from .tools import TOOLS, Context, ToolError, call_tool

log = logging.getLogger("onnx_splitpoint_tool.mcp")

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "onnx-splitpoint-tool"
INSTRUCTIONS = (
    "Controls the ONNX Splitpoint Tool on this computer: hardware setups (Jetson + accelerator on a u.RECS), "
    "energy measurements and EvaluationRuns. Reading tools answer at once. set_jetson, calibrate_m2_idle, "
    "measure_energy and start_campaign start a background job and return its id; follow it with get_job (poll "
    "sparingly, measurements take minutes and runs hours) and stop it with cancel_job. The tool's own locks "
    "decide whether hardware may be switched (an EvaluationRun blocks platform power control). Check "
    "platform_status and check_energy before measuring; never switch a Jetson that someone else is using."
)


def _version() -> str:
    try:
        from .. import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def _text(obj: Any, is_error: bool) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps(obj, ensure_ascii=False, indent=1, default=str)}],
            "isError": is_error}


class McpServer:
    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx

    def handle(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, Mapping) or msg.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if "id" not in msg:
            return None                     # notification (initialized, cancelled, ...)
        mid, method = msg["id"], msg.get("method")
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                wanted = params.get("protocolVersion")
                result: dict[str, Any] = {
                    "protocolVersion": wanted if wanted in PROTOCOLS else PROTOCOLS[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": _version()},
                    "instructions": INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.input_schema(),
                                     "annotations": t.annotations()} for t in TOOLS]}
            elif method == "tools/call":
                result = self.call(str(params.get("name") or ""), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as exc:          # protocol-level failure, not a tool error
            log.exception("MCP %s failed", method)
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(exc)}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def call(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return _text(call_tool(self.ctx, name, args), False)
        except ToolError as exc:
            return _text(exc.to_json(), True)
        except (TypeError, ValueError, OSError) as exc:
            log.info("tool %s refused: %s", name, exc)
            return _text({"error": {"code": "bad_request", "message": f"{type(exc).__name__}: {exc}"}}, True)
        except Exception as exc:         # the tool's own errors (platform, registry, ...)
            log.exception("tool %s failed", name)
            return _text({"error": {"code": "failed", "message": f"{type(exc).__name__}: {exc}"}}, True)

    def serve(self, stdin: TextIO, stdout: TextIO) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            else:
                if isinstance(msg, list):     # batch (2025-03-26)
                    reply = [r for r in (self.handle(m) for m in msg) if r is not None] or None
                else:
                    reply = self.handle(msg)
            if reply is not None:
                stdout.write(json.dumps(reply, ensure_ascii=False, default=str) + "\n")
                stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m onnx_splitpoint_tool.mcp", description=__doc__.splitlines()[0])
    ap.add_argument("--registry", default="", help="hardware_setups.yaml (default ~/.onnx_splitpoint_tool/...)")
    ap.add_argument("--runs-root", default="", help="EvaluationRuns root (default: working dir EvaluationRuns)")
    ap.add_argument("--jobs-root", default="", help="job directory (default ~/.onnx_splitpoint_tool/mcp_jobs)")
    ap.add_argument("--log-level", default="INFO")
    ns = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=ns.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ctx = Context(
        jobs=JobStore(ns.jobs_root or None),
        registry_path=Path(ns.registry).expanduser() if ns.registry else None,
        runs_root=Path(ns.runs_root).expanduser() if ns.runs_root else None,
    )
    McpServer(ctx).serve(sys.stdin, sys.stdout)
    return 0
