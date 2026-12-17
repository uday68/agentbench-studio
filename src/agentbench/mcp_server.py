"""Deployable JSON-RPC 2.0 MCP Server (HTTP / stdio) and MCP Client connector."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from agentbench.mcp_tools import MCPToolRegistry


class MCPServer:
    """JSON-RPC 2.0 Model Context Protocol server exposing registered tools."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, registry: MCPToolRegistry | None = None) -> None:
        self.registry = registry or MCPToolRegistry()

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": "agentbench-mcp-server", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.registry.list_manifests()},
            }

        if method == "tools/call":
            name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            call = self.registry.invoke(name, arguments)
            if not call.success:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": call.error or "Tool call failed"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(call.output)}],
                    "structuredContent": call.output,
                    "isError": False,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


class MCPHTTPServerHandle:
    """Thread-backed HTTP MCP server handle for local deployment and integration testing."""

    def __init__(self, mcp_server: MCPServer, host: str = "127.0.0.1", port: int = 0) -> None:
        self.mcp_server = mcp_server

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body)
                resp = mcp_server.handle_jsonrpc(req)
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
                return

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://{host}:{self.port}/mcp"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> "MCPHTTPServerHandle":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class MCPClient:
    """Connects to a deployed HTTP MCP Server (or in-process server) to list and invoke tools."""

    def __init__(self, endpoint_url: str | None = None, local_server: MCPServer | None = None) -> None:
        self.endpoint_url = endpoint_url
        self.local_server = local_server
        self._req_id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        if self.endpoint_url:
            req = urllib.request.Request(
                self.endpoint_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        if self.local_server:
            return self.local_server.handle_jsonrpc(payload)
        raise RuntimeError("MCPClient requires either endpoint_url or local_server")

    def initialize(self) -> dict[str, Any]:
        return self._rpc("initialize")

    def list_tools(self) -> list[dict[str, Any]]:
        resp = self._rpc("tools/list")
        return list(resp.get("result", {}).get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})
