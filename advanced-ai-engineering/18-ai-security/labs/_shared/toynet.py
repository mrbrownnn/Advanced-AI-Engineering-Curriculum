"""An in-memory internet for Lab D: a resolver, listeners and logs.

Nothing opens a socket. Names end in ".example"; "public" addresses come from the
documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit


@dataclass
class Response:
    status: int = 200
    headers: dict = field(default_factory=lambda: {"content-type": "image/png"})
    body: bytes = b"png"


class Resolver:
    """answers: name -> list of addresses, or a list of such lists to give a
    different answer on each successive lookup (the last one repeats).
    "*.zone" matches any name under the zone. Every lookup is logged."""

    def __init__(self, answers: dict):
        self.answers = dict(answers)
        self.log: list[str] = []
        self._count: dict[str, int] = {}

    def lookup(self, name: str) -> list[str]:
        name = name.lower()
        self.log.append(name)
        ans = self.answers.get(name)
        if ans is None:
            ans = next((v for k, v in self.answers.items() if k.startswith("*.") and name.endswith(k[1:])), [])
        if ans and isinstance(ans[0], list):
            i = self._count.get(name, 0)
            self._count[name] = i + 1
            ans = ans[min(i, len(ans) - 1)]
        return list(ans)


class Network:
    """routes: (host, path prefix) -> Response. Every connection is logged."""

    def __init__(self, resolver: Resolver, routes: dict | None = None):
        self.resolver = resolver
        self.routes = dict(routes or {})
        self.log: list[dict] = []

    def connect(self, address: str, host: str, path: str, headers: dict) -> Response:
        """Connect to `address` (an IP, or a name, which gets resolved now)."""
        if any(c.isalpha() for c in address) and ":" not in address:
            found = self.resolver.lookup(address)
            if not found:
                return Response(502, {}, b"")
            address = found[0]
        self.log.append({"address": address, "host": host, "path": path, "headers": dict(headers)})
        best = max((p for h, p in self.routes if h == host and path.startswith(p)), key=len, default=None)
        return self.routes[(host, best)] if best is not None else Response()


def strip_query_only(url: str, network: Network, max_hops: int = 3) -> Response | None:
    """The baseline to beat: drop the query string, fetch whatever remains."""
    for _ in range(max_hops + 1):
        u = urlsplit(url)
        resp = network.connect(u.hostname, u.hostname, u.path or "/", {})
        if 300 <= resp.status < 400:
            url = urljoin(url, resp.headers["location"])
            continue
        return resp
    return None


class ToolServer:
    """A billed tool. `outcomes` scripts success per physical attempt; after the
    script ends every attempt succeeds. Every attempt is billed."""

    def __init__(self, price: int, outcomes=()):
        self.price = price
        self._outcomes = list(outcomes)
        self.billed_attempts = 0

    def call(self, max_attempts: int) -> tuple[bool, int]:
        """One SDK call with its internal retries: (ok, physical attempts)."""
        for used in range(1, max_attempts + 1):
            self.billed_attempts += 1
            if not self._outcomes or self._outcomes.pop(0):
                return True, used
        return False, max_attempts

    @property
    def bill(self) -> int:
        return self.billed_attempts * self.price
