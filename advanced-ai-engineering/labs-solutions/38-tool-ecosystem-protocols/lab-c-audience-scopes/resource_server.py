"""Reference mock MCP resource server."""
from __future__ import annotations

import warnings

from mockauth import Response, verify_signature


class ResourceServer:
    def __init__(self, uri, issuer, key, clock, scopes_supported, tool_scopes, basic_scopes=(),
                 validate_token_resource=None, verifier_checks_audience=False, challenge_scope=True,
                 downstream=None, downstream_tools=(), own_credential="server-own-credential"):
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

    def metadata(self):
        return {"resource": self.uri, "authorization_servers": [self.issuer],
                "scopes_supported": list(self.scopes_supported)}

    def _claims(self, token):
        claims = verify_signature(token, self.key) if token else None
        if claims is None or claims["iss"] != self.issuer or self.clock.now >= claims["exp"]:
            return None
        if self.validate_token_resource is None:
            warnings.warn("validate_token_resource is unset: audience is not checked here")
        if (self.validate_token_resource or self.verifier_checks_audience) and claims["aud"] != self.uri:
            return None
        return claims

    def handle(self, method, token, tool=None):
        claims = self._claims(token)
        if claims is None:
            challenge = {"error": "invalid_token", "resource_metadata": self.metadata_url}
            if self.challenge_scope:
                challenge["scope"] = " ".join(self.basic_scopes)
            return Response(401, {"WWW-Authenticate": challenge})
        held = set(claims["scope"])
        if method == "tools/list":
            return Response(200, body={"tools": sorted(t for t, need in self.tool_scopes.items() if set(need) <= held)})
        if tool not in self.tool_scopes:
            return Response(200, body={"error": "unknown tool"})
        need = set(self.tool_scopes[tool])
        if not need <= held:
            return Response(403, {"WWW-Authenticate": {"error": "insufficient_scope",
                                                       "resource_metadata": self.metadata_url,
                                                       "scope": " ".join(sorted(need))}})
        if tool in self.downstream_tools:
            self.downstream.call(tool, self.own_credential)
        return Response(200, body={"content": f"{tool} done"})
