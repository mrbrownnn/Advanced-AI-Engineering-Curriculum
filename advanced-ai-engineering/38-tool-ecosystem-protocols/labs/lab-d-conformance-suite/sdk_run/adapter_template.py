"""Adapter from the pinned python-sdk to the lab's target interface. NOT EXECUTED.

Fill it in from the source at commit 77001c96f9507be0f4d009b83210a384a5e08bda.
"""
from __future__ import annotations


class SdkTarget:
    resource = "https://files.example/mcp"

    def __init__(self, hardened: bool):
        self.hardened = hardened
        self.logs: list[str] = []

    def issue_token(self, resource: str | None = None, scopes=("files:read",)) -> str:
        raise NotImplementedError("HINT: a local test verifier that reports the token's resource")

    def register(self, name: str, reply: str) -> None:
        raise NotImplementedError("HINT: trace MCPServer.add_tool")

    def break_schema_lookup(self) -> None:
        raise NotImplementedError("HINT: find get_tool_input_schema and make it raise")

    def call(self, tool: str, arguments: dict, token: str | None, version: str = "2026-07-28",
             headers: dict | None = None):
        raise NotImplementedError("HINT: send over the SDK's HTTP app and return status, headers, body")
