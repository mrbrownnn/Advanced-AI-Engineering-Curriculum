"""Mock MCP resource server (Lesson 38.5). Fill the TODOs.

handle(method, token, tool=None) -> mockauth.Response
  Checks, before anything else: signature, issuer, expiry (expired when
  clock.now >= exp), then audience.
    Audience is checked when validate_token_resource is truthy OR
    verifier_checks_audience is True: claims["aud"] must equal self.uri.
    validate_token_resource=None (the pinned SDK's default) issues a
    warnings.warn and behaves as False.
  Failure -> 401, headers["WWW-Authenticate"] = {"error": "invalid_token",
    "resource_metadata": self.metadata_url} plus "scope" (space-separated
    basic_scopes) when challenge_scope is True.
  method "tools/list" -> 200, body {"tools": [names the token's scopes permit, sorted]}
  method "tools/call" -> unknown tool: 200, body {"error": "unknown tool"}
    missing scope: 403, {"error": "insufficient_scope", "resource_metadata": ...,
    "scope": space-separated scopes the tool needs, sorted}
    allowed: 200, body {"content": ...}. A tool listed in downstream_tools calls
    self.downstream.call(tool, self.own_credential).
"""
from __future__ import annotations


class ResourceServer:
    def __init__(self, uri: str, issuer: str, key: bytes, clock, scopes_supported, tool_scopes: dict,
                 basic_scopes=(), validate_token_resource: bool | None = None,
                 verifier_checks_audience: bool = False, challenge_scope: bool = True,
                 downstream=None, downstream_tools=(), own_credential: str = "server-own-credential"):
        self.uri, self.issuer, self.key, self.clock = uri, issuer, key, clock
        self.scopes_supported = list(scopes_supported)
        self.tool_scopes = dict(tool_scopes)
        self.basic_scopes = list(basic_scopes)
        self.validate_token_resource = validate_token_resource
        self.verifier_checks_audience = verifier_checks_audience
        self.challenge_scope = challenge_scope
        self.downstream, self.downstream_tools = downstream, set(downstream_tools)
        self.own_credential = own_credential
        self.metadata_url = uri + "/.well-known/oauth-protected-resource"

    def metadata(self) -> dict:
        """{"resource", "authorization_servers": [issuer], "scopes_supported"}."""
        raise NotImplementedError("HINT: TODO")

    def handle(self, method: str, token: str | None, tool: str | None = None):
        raise NotImplementedError("HINT: TODO: the order of checks decides 401 or 403")
