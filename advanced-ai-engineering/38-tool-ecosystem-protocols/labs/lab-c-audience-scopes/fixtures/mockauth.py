"""Test-token signing, simulated clock, response type, downstream recorder. Provided.

Tokens are HMAC-signed JSON with a key generated for each run. This is a test
fixture. It is not a token format to deploy.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field


def new_key() -> bytes:
    return secrets.token_bytes(32)


def sign(claims: dict, key: bytes) -> str:
    body = base64.urlsafe_b64encode(json.dumps(claims, sort_keys=True).encode()).decode()
    return body + "." + hmac.new(key, body.encode(), hashlib.sha256).hexdigest()


def verify_signature(token: str, key: bytes) -> dict | None:
    """The claims, or None if the token is malformed or the signature is wrong.
    It does NOT check expiry, issuer, audience, or scope."""
    try:
        body, mac = token.split(".")
        if not hmac.compare_digest(mac, hmac.new(key, body.encode(), hashlib.sha256).hexdigest()):
            return None
        return json.loads(base64.urlsafe_b64decode(body))
    except (ValueError, AttributeError):
        return None


class Clock:
    def __init__(self):
        self.now = 0.0


@dataclass
class Response:
    status: int
    headers: dict = field(default_factory=dict)  # "WWW-Authenticate" holds a dict of parameters
    body: dict = field(default_factory=dict)


class Downstream:
    """Another API your server calls. Records which credential it received."""

    def __init__(self):
        self.credentials: list[str] = []

    def call(self, tool: str, credential: str) -> str:
        self.credentials.append(credential)
        return "ok"
