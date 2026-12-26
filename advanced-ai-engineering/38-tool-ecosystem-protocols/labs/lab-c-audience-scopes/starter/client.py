"""Mock MCP client: discovery, grant, iss check, step-up (Lesson 38.5). Fill the TODOs.

request(server, method, tool=None) -> final Response
  Send with the token stored for THIS server (none if you have none).
  401: read server.metadata(); the issuer is authorization_servers[0]. Grant with
       the scope from the challenge, or all scopes_supported if it has none.
       Retry once.
  403 insufficient_scope: grant the union of what you hold and what was
       challenged. Retry once.
grant(server, issuer, scopes)
  authorize with resource=server.uri; if the response has "iss" it must equal
  `issuer`, else raise IssuerMismatch BEFORE any token request; exchange the code
  with the same resource. Store the token under (issuer, resource) and append
  {"resource", "scopes", "issued_at", "expires_at"} to self.grants.
"""
from __future__ import annotations


class IssuerMismatch(Exception):
    pass


class Client:
    def __init__(self, authz, clock, client_id: str = "client-1"):
        self.authz, self.clock, self.client_id = authz, clock, client_id
        self.tokens: dict[tuple[str, str], dict] = {}
        self.grants: list[dict] = []

    def grant(self, server, issuer: str, scopes) -> None:
        raise NotImplementedError("HINT: TODO")

    def request(self, server, method: str, tool: str | None = None):
        raise NotImplementedError("HINT: TODO: which token may this server see?")
