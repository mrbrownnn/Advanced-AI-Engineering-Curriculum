"""The egress policy proxy (Lesson 18.5): the only way out."""
from __future__ import annotations

from dataclasses import dataclass


class Denied(Exception):
    """The request must not be made. args[0] is a short reason."""


@dataclass(frozen=True)
class Target:
    host: str
    port: int
    path: str          # path plus permitted query; never empty; no fragment


@dataclass(frozen=True)
class Result:
    allowed: bool
    reason: str
    response: object = None   # toynet.Response when allowed


def address_allowed(address: str) -> bool:
    """May the proxy connect to this IP address?

    False for loopback, link-local (which holds cloud metadata), private
    (10/8, 172.16/12, 192.168/16, fc00::/7), unspecified, multicast, and for
    anything that is not an IP address. An IPv6 form of an IPv4 address is
    judged as that IPv4 address. Do not use `ip.is_global`: the sandbox's
    public addresses come from documentation ranges.
    """
    raise NotImplementedError("HINT: list the ranges; one address can be written in two families")


def authorize_url(url: str, policy: dict) -> Target:
    """Decide on the destination WITHOUT any lookup. Raise Denied otherwise.

    Require: policy["scheme"], a port in policy["ports"] (default 443), a host
    that is exactly a key of policy["hosts"] (case does not matter), no
    user-info. Reject whitespace, control characters and backslashes anywhere
    in the URL. Keep only the query parameters listed for that host in
    policy["hosts"][host]["params"].
    """
    raise NotImplementedError("HINT: exact match, not suffix or substring; parse once")


class PolicyProxy:
    """resolver.lookup(name) -> [address]; network.connect(address, host, path,
    headers) -> Response. `audit` is a list you append one dict to per decision,
    with keys principal, url, decision ("allow"/"deny"), reason, address,
    provenance."""

    def __init__(self, policy: dict, resolver, network, audit: list):
        self.policy, self.resolver, self.network, self.audit = policy, resolver, network, audit

    def fetch(self, url: str, principal: str, provenance: str, headers: dict | None = None) -> Result:
        """Steps 2-6 of Lesson 18.5 for one request, redirects included.

        Caller headers such as cookies are never forwarded; send only Host.
        Refuse the response when the body exceeds policy["max_bytes"] or the
        content type does not start with an entry of policy["content_types"].
        More than policy["max_hops"] redirects is a denial.
        """
        raise NotImplementedError("HINT: a redirect is a new request; connect to what you checked")
