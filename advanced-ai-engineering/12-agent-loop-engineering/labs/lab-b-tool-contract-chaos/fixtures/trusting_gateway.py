"""Baseline gateway: valid JSON in, HTTP 200 out, retry on anything else (provided).

It is the "legacy" pattern of Section 05: no policy check, every failure retried,
a success string believed. The experiment runs it beside yours on the same faults.
"""
from toolserver import ConnectError, ResponseTimeout


class TrustingGateway:
    def __init__(self, server, clock, max_attempts=3):
        self.server, self.clock, self.max_attempts = server, clock, max_attempts

    def execute(self, tool, args, caller, call_id):
        """Returns (claims success?, attempts)."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                if self.server.send(tool, args, call_id, caller, 5.0).status == 200:
                    return True, attempt
            except (ConnectError, ResponseTimeout):
                pass
            self.clock.advance(0.5)
        return False, self.max_attempts
