"""Event simulator for the loaded test: FIFO queue, identical workers, deadline cancellation.

All branches of a request join the queue on arrival. After the last branch, orchestration
runs on the host, then the verifier task joins the queue. At arrival + deadline an unfinished
request is cancelled: queued tasks are dropped and running ones stop at once. The work they
already executed stays on the bill.
"""
from __future__ import annotations

import heapq
from collections import deque
from itertools import count


def serve(requests, assign: dict, *, workers: int, deadline_s: float, orchestration_s: float = 0.05) -> list[dict]:
    """assign: {request_id: strategy}. One record per request, in input order:
    {"id", "group", "strategy", "arrival_s", "finish_s" (None if cancelled), "executed_s", "correct"}.
    "correct" says whether the answer would be right; it is only useful if it was delivered."""
    seq, events, queue, idle = count(), [], deque(), workers
    st = {}
    for r in requests:
        o = r.outcomes[assign[r.request_id]]
        st[r.request_id] = {"o": o, "left": len(o.branches), "exec": 0.0, "finish": None, "dead": False, "run": {}}
        heapq.heappush(events, (r.arrival_s, next(seq), "arrive", r.request_id, None))
        heapq.heappush(events, (r.arrival_s + deadline_s, next(seq), "deadline", r.request_id, None))
    while events:
        now, _, kind, rid, arg = heapq.heappop(events)
        s = st[rid]
        if kind == "arrive":
            queue.extend((rid, d, "branch") for d in s["o"].branches)
        elif kind == "verify" and not s["dead"]:
            queue.append((rid, s["o"].verifier_s, "verifier"))
        elif kind == "finish" and not s["dead"]:
            s["finish"] = now
        elif kind == "deadline" and s["finish"] is None:
            s["dead"] = True
            for start in s["run"].values():
                s["exec"] += now - start
                idle += 1
            s["run"] = {}
        elif kind == "done" and arg[0] in s["run"]:
            s["exec"] += now - s["run"].pop(arg[0])
            idle += 1
            s["left"] -= arg[1] == "branch"
            if arg[1] == "branch" and s["left"] == 0:
                nxt = "verify" if s["o"].verifier_s else "finish"
                heapq.heappush(events, (now + orchestration_s, next(seq), nxt, rid, None))
            elif arg[1] == "verifier":
                s["finish"] = now
        while idle and queue:
            q, d, what = queue.popleft()
            if st[q]["dead"]:
                continue
            task = next(seq)
            idle -= 1
            st[q]["run"][task] = now
            heapq.heappush(events, (now + d, task, "done", q, (task, what)))
    return [{"id": r.request_id, "group": r.group, "strategy": assign[r.request_id], "arrival_s": r.arrival_s,
             "finish_s": st[r.request_id]["finish"], "executed_s": st[r.request_id]["exec"],
             "correct": r.outcomes[assign[r.request_id]].correct} for r in requests]
