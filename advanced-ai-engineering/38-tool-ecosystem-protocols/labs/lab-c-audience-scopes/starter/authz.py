"""Mock authorization server (Lesson 38.5). Fill the TODOs.

authorize(client_id, resource, scopes) -> {"code": str, "iss": str}
  "iss" is omitted when send_iss is False, and equals iss_override when that is set.
token(code, resource) -> {"access_token": str, "scope": [...], "expires_at": float}
  A code works once. Raise AuthError for an unknown or used code, or when
  honors_resource and `resource` differs from the one given to authorize.
Token claims (sign with mockauth.sign): "iss" (self.issuer), "aud", "scope"
  (sorted list), "exp" (clock.now + ttl_s), "sub" (client_id).
  aud is the requested resource if honors_resource, else self.issuer. (What a
  server that ignores `resource` puts there is an assumption of this mock.)
"""
from __future__ import annotations


class AuthError(Exception):
    pass


class AuthorizationServer:
    def __init__(self, issuer: str, key: bytes, clock, honors_resource: bool = True, ttl_s: float = 3600,
                 send_iss: bool = True, iss_override: str | None = None):
        self.issuer, self.key, self.clock = issuer, key, clock
        self.honors_resource, self.ttl_s = honors_resource, ttl_s
        self.send_iss, self.iss_override = send_iss, iss_override

    def authorize(self, client_id: str, resource: str, scopes) -> dict:
        raise NotImplementedError("HINT: TODO")

    def token(self, code: str, resource: str) -> dict:
        raise NotImplementedError("HINT: TODO")
