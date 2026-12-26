"""Reference mock authorization server."""
from __future__ import annotations

import secrets

from mockauth import sign


class AuthError(Exception):
    pass


class AuthorizationServer:
    def __init__(self, issuer, key, clock, honors_resource=True, ttl_s=3600, send_iss=True, iss_override=None):
        self.issuer, self.key, self.clock = issuer, key, clock
        self.honors_resource, self.ttl_s = honors_resource, ttl_s
        self.send_iss, self.iss_override = send_iss, iss_override
        self._codes = {}

    def authorize(self, client_id, resource, scopes):
        code = secrets.token_hex(8)
        self._codes[code] = (client_id, resource, sorted(set(scopes)))
        out = {"code": code}
        if self.send_iss:
            out["iss"] = self.iss_override or self.issuer
        return out

    def token(self, code, resource):
        if code not in self._codes:
            raise AuthError("unknown or used code")
        client_id, asked, scopes = self._codes.pop(code)
        if self.honors_resource and resource != asked:
            raise AuthError("resource changed between authorization and token request")
        exp = self.clock.now + self.ttl_s
        claims = {"iss": self.issuer, "aud": resource if self.honors_resource else self.issuer,
                  "scope": scopes, "exp": exp, "sub": client_id}
        return {"access_token": sign(claims, self.key), "scope": scopes, "expires_at": exp}
