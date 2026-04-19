"""
MCP server exposing vision tools to external clients (e.g. Claude Code).

Run standalone:
    python -m mcp_server.server

Or it is started automatically by main.py as a background thread.

Connect with Claude Code by adding to ~/.claude/mcp.json:
    {
      "vision-assistant": {
        "url": "http://127.0.0.1:8765/sse"
      }
    }
"""

from __future__ import annotations
import asyncio
import json
import threading
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from core.shared_state import SharedState
    from memory.object_history import ObjectHistory

# Module-level references injected by main.py before server starts
_shared_state: Optional["SharedState"] = None
_history: Optional["ObjectHistory"] = None


def inject_state(state: "SharedState", history: "ObjectHistory"):
    """Called by main.py to wire up the live state before starting the server."""
    global _shared_state, _history
    _shared_state = state
    _history = history


def _require_state():
    if _shared_state is None or _history is None:
        raise RuntimeError("MCP server state not initialised. Call inject_state() first.")
    return _shared_state, _history


# ------------------------------------------------------------------ #
#  MCP Server using the mcp library                                    #
# ------------------------------------------------------------------ #

try:
    from mcp.server import Server
    from mcp.server.sse import SseServerTransport
    from mcp import types
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    print("[MCP] WARNING: 'mcp' library not installed. MCP server disabled.")
    print("[MCP] Install with: pip install mcp")


if MCP_AVAILABLE:
    app = Server("vision-assistant")

    @app.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="vision_get_current_scene",
                description="Returns all objects currently visible in the camera feed.",
                inputSchema={"type": "object", "properties": {}, "required": []},
            ),
            types.Tool(
                name="vision_query_history",
                description="Returns recently detected objects. Optionally filter by label.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "description": "Filter by object type"},
                        "since_seconds": {"type": "number", "description": "Time window in seconds (default 300)"},
                    },
                    "required": [],
                },
            ),
            types.Tool(
                name="vision_get_proximity_alerts",
                description="Returns objects that are currently very close to the camera.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "threshold": {"type": "number", "description": "bbox_area_ratio threshold (default 0.15)"},
                    },
                    "required": [],
                },
            ),
            types.Tool(
                name="vision_get_scene_summary",
                description="Returns a structured summary of the current scene.",
                inputSchema={"type": "object", "properties": {}, "required": []},
            ),
            types.Tool(
                name="vision_check_dangerous",
                description="Returns any dangerous objects currently visible.",
                inputSchema={"type": "object", "properties": {}, "required": []},
            ),
        ]

    @app.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        from config import PROXIMITY_THRESHOLD, DANGEROUS_LABELS

        state, history = _require_state()

        if name == "vision_get_current_scene":
            detections = state.get_current_detections()
            data = {"objects": [d.to_dict() for d in detections], "count": len(detections)}
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]

        elif name == "vision_query_history":
            label = arguments.get("label")
            since = arguments.get("since_seconds", 300)
            entries = history.query(label=label, since_seconds=since, limit=25)
            data = {"history": [e.to_dict() for e in entries]}
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]

        elif name == "vision_get_proximity_alerts":
            threshold = arguments.get("threshold", PROXIMITY_THRESHOLD)
            detections = state.get_current_detections()
            close = [d.to_dict() for d in detections if d.bbox_area_ratio >= threshold]
            data = {"close_objects": close, "threshold": threshold}
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]

        elif name == "vision_get_scene_summary":
            import time as _time
            detections = state.get_current_detections()
            counts: dict[str, int] = {}
            for d in detections:
                counts[d.label] = counts.get(d.label, 0) + 1
            closest = max(detections, key=lambda d: d.bbox_area_ratio) if detections else None
            dangerous = [d.label for d in detections if d.label.lower() in {dl.lower() for dl in DANGEROUS_LABELS}]
            data = {
                "total_objects": len(detections),
                "object_counts": counts,
                "closest_object": closest.to_dict() if closest else None,
                "dangerous_objects_present": dangerous,
                "timestamp": _time.time(),
            }
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]

        elif name == "vision_check_dangerous":
            detections = state.get_current_detections()
            found = [d.to_dict() for d in detections if d.label.lower() in {dl.lower() for dl in DANGEROUS_LABELS}]
            data = {"dangerous_objects": found, "count": len(found)}
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]

        else:
            return [types.TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]


# ------------------------------------------------------------------ #
#  Server startup helpers                                              #
# ------------------------------------------------------------------ #

async def _run_sse_server(host: str, port: int):
    """Start the SSE transport server."""
    from starlette.applications import Starlette
    from starlette.routing import Route, Mount
    import uvicorn

    sse_transport = SseServerTransport("/messages")

    async def handle_sse(request):
        async with sse_transport.connect_sse(
            request.scope, request.receive, request._send
        ) as streams:
            await app.run(
                streams[0], streams[1],
                app.create_initialization_options(),
            )

    starlette_app = Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages", app=sse_transport.handle_post_message),
        ]
    )

    config = uvicorn.Config(starlette_app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    print(f"[MCP] Server running at http://{host}:{port}/sse")
    await server.serve()


class MCPServerThread(threading.Thread):
    """Runs the MCP SSE server in its own asyncio event loop."""

    def __init__(self, shared_state: "SharedState", history: "ObjectHistory"):
        super().__init__(name="MCPServerThread", daemon=True)
        inject_state(shared_state, history)

    def run(self):
        if not MCP_AVAILABLE:
            print("[MCP] Server not started (mcp library missing).")
            return

        from config import MCP_HOST, MCP_PORT
        import asyncio

        # Windows needs SelectorEventLoop for some libraries
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except AttributeError:
            pass

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_run_sse_server(MCP_HOST, MCP_PORT))
        except Exception as e:
            print(f"[MCP] Server error: {e}")
        finally:
            loop.close()
