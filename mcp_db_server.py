"""
Embedded MCP Server & McpClientManager for Ontology Studio.

Implements JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) for:
- `mcp_db_inspect_permissions`
- `mcp_db_query_integration`
- `mcp_db_build_ontology`
"""

import json
import uuid
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable, Optional

INTERNAL_MCP_KEY = str(uuid.uuid4())


def get_internal_mcp_auth_header() -> str:
    return f"Bearer {INTERNAL_MCP_KEY}"


@dataclass
class McpToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]
    is_mutative: bool = False
    handler: Optional[Callable[[dict[str, Any]], Any]] = None


class EmbeddedMcpServer:
    """In-process JSON-RPC 2.0 MCP Server (`/api/mcp`)."""

    def __init__(self) -> None:
        self._tools: dict[str, McpToolDef] = {}

    def register_tool(self, tool: McpToolDef) -> None:
        self._tools[tool.name] = tool

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": t.input_schema,
                "isMutative": t.is_mutative,
            }
            for t in self._tools.values()
        ]

    def handle_jsonrpc(self, payload: dict[str, Any], auth_header: Optional[str] = None) -> dict[str, Any]:
        if auth_header != get_internal_mcp_auth_header():
            return {
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "error": {"code": -32001, "message": "Unauthorized MCP request"},
            }

        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "Ontology-Embedded-MCP-Server", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            tool = self._tools.get(tool_name)
            if not tool or not tool.handler:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Tool '{tool_name}' not found"},
                }
            try:
                result = tool.handler(args)
                return {"jsonrpc": "2.0", "id": req_id, "result": result}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method '{method}' not supported"},
        }


@dataclass
class ActiveMcpConnection:
    server_id: str
    name: str
    endpoint_url: str
    auth_header: Optional[str] = None
    timeout_sec: int = 60
    cached_tools: list[dict[str, Any]] = field(default_factory=list)


class McpClientManager:
    """Singleton MCP Client Manager mirroring AgenticAI_Ops_Platform's McpClientManager."""

    _instance: Optional["McpClientManager"] = None

    def __init__(self, embedded_server: EmbeddedMcpServer) -> None:
        self._embedded_server = embedded_server
        self._connections: dict[str, ActiveMcpConnection] = {}
        self._req_counter = 0

    @classmethod
    def get_instance(cls, embedded_server: Optional[EmbeddedMcpServer] = None) -> "McpClientManager":
        if cls._instance is None:
            if embedded_server is None:
                embedded_server = EMBEDDED_MCP_SERVER
            cls._instance = cls(embedded_server)
        return cls._instance

    def _send_rpc(self, server_id: str, method: str, params: dict[str, Any]) -> dict[str, Any]:
        conn = self._connections.get(server_id)
        if not conn:
            raise RuntimeError(f"MCP Server '{server_id}' is not registered.")

        self._req_counter += 1
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": self._req_counter,
            "method": method,
            "params": params,
        }

        if conn.endpoint_url == "/api/mcp":
            resp = self._embedded_server.handle_jsonrpc(rpc_payload, conn.auth_header)
        else:
            headers = {"Content-Type": "application/json"}
            if conn.auth_header:
                headers["Authorization"] = conn.auth_header
            req = urllib.request.Request(
                conn.endpoint_url,
                data=json.dumps(rpc_payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=conn.timeout_sec) as r:
                resp = json.loads(r.read().decode("utf-8"))

        if "error" in resp and resp["error"]:
            raise RuntimeError(resp["error"].get("message", "MCP RPC Error"))
        return resp.get("result") or {}

    def register_server(
        self,
        server_id: str,
        name: str,
        endpoint_url: str = "/api/mcp",
        auth_header: Optional[str] = None,
        timeout_sec: int = 60,
    ) -> dict[str, Any]:
        conn = ActiveMcpConnection(
            server_id=server_id,
            name=name,
            endpoint_url=endpoint_url,
            auth_header=auth_header,
            timeout_sec=timeout_sec,
        )
        self._connections[server_id] = conn
        try:
            self._send_rpc(
                server_id,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "clientInfo": {"name": "Ontology-MCP-Client", "version": "1.0.0"},
                },
            )
            tools_res = self._send_rpc(server_id, "tools/list", {})
            tools = tools_res.get("tools") or []
            conn.cached_tools = tools
            return {"success": True, "serverId": server_id, "toolsDiscovered": len(tools), "tools": tools}
        except Exception as exc:
            self._connections.pop(server_id, None)
            return {"success": False, "serverId": server_id, "toolsDiscovered": 0, "error": str(exc)}

    def list_all_available_tools(self) -> list[dict[str, Any]]:
        out = []
        for sid, conn in self._connections.items():
            for t in conn.cached_tools:
                out.append({**t, "serverId": sid})
        return out

    def execute_tool(self, server_id: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        conn = self._connections.get(server_id)
        if not conn:
            raise RuntimeError(f"MCP Server '{server_id}' is not connected.")
        return self._send_rpc(server_id, "tools/call", {"name": tool_name, "arguments": args})


EMBEDDED_MCP_SERVER = EmbeddedMcpServer()
