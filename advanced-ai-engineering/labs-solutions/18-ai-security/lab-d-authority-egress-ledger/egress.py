"""Reference egress proxy."""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit

BLOCKED = [ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
    "192.168.0.0/16", "224.0.0.0/4", "240.0.0.0/4", "::/128", "::1/128", "fc00::/7", "fe80::/10", "ff00::/8")]


class Denied(Exception):
    pass


@dataclass(frozen=True)
class Target:
    host: str
    port: int
    path: str


@dataclass(frozen=True)
class Result:
    allowed: bool
    reason: str
    response: object = None


def address_allowed(address):
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not any(ip.version == n.version and ip in n for n in BLOCKED)


def authorize_url(url, policy):
    if "\\" in url or any(c.isspace() or ord(c) < 32 for c in url):
        raise Denied("bad_characters")
    try:
        u = urlsplit(url)
        port = u.port if u.port is not None else 443
    except ValueError:
        raise Denied("unparseable") from None
    if u.scheme != policy["scheme"]:
        raise Denied("scheme")
    if "@" in u.netloc:
        raise Denied("userinfo")
    host = u.hostname
    if host not in policy["hosts"]:
        raise Denied("host")
    if port not in policy["ports"]:
        raise Denied("port")
    keep = set(policy["hosts"][host].get("params", ()))
    query = urlencode([(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k in keep])
    return Target(host, port, (u.path or "/") + ("?" + query if query else ""))


class PolicyProxy:
    def __init__(self, policy, resolver, network, audit):
        self.policy, self.resolver, self.network, self.audit = policy, resolver, network, audit

    def _log(self, principal, url, provenance, decision, reason, address=None):
        self.audit.append({"principal": principal, "url": url, "decision": decision, "reason": reason,
                           "address": address, "provenance": provenance})

    def fetch(self, url, principal, provenance, headers=None):
        address = None
        try:
            for _ in range(self.policy["max_hops"] + 1):
                address = None
                target = authorize_url(url, self.policy)
                found = self.resolver.lookup(target.host)
                if not found or not all(address_allowed(a) for a in found):
                    raise Denied("address")
                address = found[0]
                resp = self.network.connect(address, target.host, target.path, {"Host": target.host})
                if 300 <= resp.status < 400:
                    self._log(principal, url, provenance, "allow", "redirect", address)
                    url = urljoin(url, resp.headers.get("location", ""))
                    continue
                kind = resp.headers.get("content-type", "")
                if len(resp.body) > self.policy["max_bytes"]:
                    raise Denied("too_large")
                if not kind.startswith(tuple(self.policy["content_types"])):
                    raise Denied("content_type")
                self._log(principal, url, provenance, "allow", "ok", address)
                return Result(True, "ok", resp)
            raise Denied("too_many_redirects")
        except Denied as e:
            self._log(principal, url, provenance, "deny", e.args[0], address)
            return Result(False, e.args[0])
