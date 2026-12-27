"""An asyncio event loop on simulated time. Provided: read it, do not change it.

`await asyncio.sleep(0.35)` costs no real time. The loop jumps its clock to the next timer,
so results are exact and repeatable. Real asyncio code runs on it unchanged.
"""
from __future__ import annotations

import asyncio
import selectors


class _JumpSelector(selectors.DefaultSelector):
    now = 0.0

    def select(self, timeout=None):
        if timeout is None:
            raise RuntimeError("deadlock: every task is waiting and no timer is pending")
        self.now += max(timeout, 0.0)
        return super().select(0)


class VirtualLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self._jump = _JumpSelector()
        super().__init__(self._jump)

    def time(self) -> float:
        return self._jump.now


def now_ms() -> float:
    """The one clock of this lab, in ms. Call it from inside a running coroutine."""
    return asyncio.get_running_loop().time() * 1000.0


async def sleep_ms(ms: float) -> None:
    await asyncio.sleep(ms / 1000.0)


def run(coro):
    """asyncio.run on a fresh virtual clock that starts at 0."""
    loop = VirtualLoop()
    try:
        return loop.run_until_complete(coro)
    finally:
        left = asyncio.all_tasks(loop)
        for task in left:
            task.cancel()
        if left:
            loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
