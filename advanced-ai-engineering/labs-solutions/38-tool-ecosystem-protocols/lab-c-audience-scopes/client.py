"""Reference mock MCP client."""
from __future__ import annotations


class IssuerMismatch(Exception):
    pass


class Client:
    def __init__(self, authz, clock, client_id="client-1"):
        self.authz, self.clock, self.client_id = authz, clock, client_id
        self.tokens, self.grants = {}, []

    def grant(self, server, issuer, scopes):
        response = self.authz.authorize(self.client_id, server.uri, scopes)
        if "iss" in response and response["iss"] != issuer:
            raise IssuerMismatch(response["iss"])
        token = self.authz.token(response["code"], server.uri)
        self.tokens[issuer, server.uri] = token
        self.grants.append({"resource": server.uri, "scopes": token["scope"],
                            "issued_at": self.clock.now, "expires_at": token["expires_at"]})

    def _held(self, server):
        for (_, resource), token in self.tokens.items():
            if resource == server.uri:
                return token
        return None

    def request(self, server, method, tool=None):
        def send():
            held = self._held(server)
            return server.handle(method, held["access_token"] if held else None, tool)

        response = send()
        if response.status == 401:
            meta = server.metadata()
            challenged = response.headers["WWW-Authenticate"].get("scope")
            scopes = challenged.split() if challenged else meta["scopes_supported"]
            self.grant(server, meta["authorization_servers"][0], scopes)
            response = send()
        if response.status == 403:
            meta = server.metadata()
            wanted = set(response.headers["WWW-Authenticate"]["scope"].split()) | set(self._held(server)["scope"])
            self.grant(server, meta["authorization_servers"][0], sorted(wanted))
            response = send()
        return response
