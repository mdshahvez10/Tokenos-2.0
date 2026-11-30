"""MCP adapter: the only module that imports the MCP SDK (design decision 6).

Targets the 2026-07-28 spec through the Python SDK v2 `Client`.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from mcp import Client

from tokenos.models import ToolSpec


class MCPAdapter(Protocol):
    async def __aenter__(self) -> MCPAdapter: ...
    async def __aexit__(self, *exc: object) -> None: ...
    async def list_tools(self) -> list[ToolSpec]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


class SDKv2Adapter:
    """Wraps mcp.Client. `target` is an MCPServer (in-process) or a streamable-HTTP URL."""

    def __init__(self, target: Any, server_name: str = "commerce") -> None:
        self._client = Client(target)
        self._server_name = server_name

    async def __aenter__(self) -> SDKv2Adapter:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.__aexit__(*exc)

    async def list_tools(self) -> list[ToolSpec]:
        listing = await self._client.list_tools()
        specs = []
        for t in listing.tools:
            side = (t.meta or {}).get("tokenos/side_effect")
            if side is None and t.annotations is not None:
                side = "read" if t.annotations.read_only_hint else "write"
            specs.append(
                ToolSpec(
                    name=t.name,
                    description=t.description or "",
                    input_schema=t.input_schema,
                    side_effect=side or "write",
                    server=self._server_name,
                )
            )
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._client.call_tool(name, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        try:
            payload = json.loads(text) if text else {}
        except json.JSONDecodeError:
            payload = {"text": text}
        if not isinstance(payload, dict):
            payload = {"result": payload}
        if result.is_error:
            payload.setdefault("error", text or "tool error")
        return payload


class MultiServerAdapter:
    """Several MCP servers behind one interface; calls are routed by tool name."""

    def __init__(self, targets: dict[str, Any]) -> None:
        self._adapters = {name: SDKv2Adapter(t, server_name=name) for name, t in targets.items()}
        self._route: dict[str, str] = {}

    async def __aenter__(self) -> MultiServerAdapter:
        for a in self._adapters.values():
            await a.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        for a in reversed(list(self._adapters.values())):
            await a.__aexit__(*exc)

    async def list_tools(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for name, a in self._adapters.items():
            for t in await a.list_tools():
                if t.name in self._route:
                    raise ValueError(f"tool {t.name} is exposed by two servers")
                self._route[t.name] = name
                specs.append(t)
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        server = self._route.get(name)
        if server is None:
            return {"error": f"unknown tool {name}"}
        return await self._adapters[server].call_tool(name, arguments)
