"""Discrete-event simulator of a replica fleet. You write the five handlers at the bottom.

The model (all times are simulated and follow from Config):
- One replica = one model-parallel group. It prefills one request at a time, in FIFO order.
- A prefill takes uncached_tokens / prefill_tokens_per_s, times the replica's slowdown.
- The first token appears when the prefill ends. Then the request decodes on its own at
  tpot_s per token, times the slowdown. Decode does not compete with prefill here.
- Each replica remembers the last cache_prefixes prefixes it prefilled (least recently used
  goes first). A hit skips prefix_tokens.
- A fault stops a whole replica at once. The router notices after detect_s. Until then it
  keeps sending requests there. The replica returns after reload_s more, with an empty cache.
"""
from __future__ import annotations

import heapq
import itertools
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from router import View


@dataclass(frozen=True)
class Config:
    replicas: int
    prefill_tokens_per_s: float = 20_000
    tpot_s: float = 0.02
    cache_prefixes: int = 8
    detect_s: float = 2.0
    reload_s: float = 70.0


@dataclass
class Job:
    """One request while it is in the fleet."""
    rid: int
    prefix: int
    arrival_s: float
    prefix_tokens: int
    other_tokens: int             # tokens that no cache holds: the suffix, plus lost output
    output_left: int              # output tokens still to produce
    first_s: float | None = None  # first token time; set once, never moved
    finish_s: float | None = None
    output_tokens: int = 0
    decode_start_s: float = 0.0   # time of the first token of the current attempt
    decode_tpot_s: float = 0.0
    cached: bool = False          # hit or miss of the last attempt
    replicas: list = field(default_factory=list)  # every replica that got this job
    work: float = 0.0             # load estimate given to the router

    @property
    def ttft_s(self):
        return self.first_s - self.arrival_s

    @property
    def tpot_s(self):
        """Mean gap after the first token. A recovery stall is inside this number."""
        return (self.finish_s - self.first_s) / max(1, self.output_tokens - 1)


@dataclass
class Replica:
    id: int
    alive: bool = True            # really running
    listed: bool = True           # the router believes it is up
    slowdown: float = 1.0
    epoch: int = 0                # grows at every fault
    queue: deque = field(default_factory=deque)
    running: Job | None = None
    decoding: dict = field(default_factory=dict)      # rid -> Job
    cache: OrderedDict = field(default_factory=OrderedDict)

    @property
    def load(self):
        return sum(j.work for j in self.queue) + (self.running.work if self.running else 0.0)


class Fleet:
    """Provided: clock, event queue, routing. Yours: what each event does to a replica."""

    def __init__(self, cfg: Config, policy):
        self.cfg, self.policy = cfg, policy
        self.replicas = [Replica(i) for i in range(cfg.replicas)]
        self.now, self._heap, self._order = 0.0, [], itertools.count()
        self.unplaced: list[Job] = []             # jobs that wait because every replica is delisted
        self.prefill_log: list[tuple] = []        # (replica, start_s, end_s, tokens) of finished prefills
        self.back_s: list[tuple] = []             # (replica, time) of each return to service

    def at(self, time_s, handler, *args):
        """Call handler(*args) at simulated time time_s."""
        heapq.heappush(self._heap, (time_s, next(self._order), handler, args))

    def run(self, requests, faults=(), slowdowns=()) -> list[Job]:
        """faults: (time_s, replica). slowdowns: (time_s, replica, factor). Returns all jobs by rid."""
        jobs = [Job(r.rid, r.prefix, r.arrival_s, r.prefix_tokens, r.suffix_tokens, r.output_tokens,
                    output_tokens=r.output_tokens) for r in requests]
        for t, i, s in slowdowns:
            self.at(t, setattr, self.replicas[i], "slowdown", s)
        for t, i in faults:
            self.at(t, self.on_fault, self.replicas[i])
        for j in jobs:
            self.at(j.arrival_s, self.route, j)
        while self._heap:
            self.now, _, handler, args = heapq.heappop(self._heap)
            handler(*args)
        return jobs

    def route(self, job: Job):
        views = [View(r.id, r.load) for r in self.replicas if r.listed]
        if not views:
            self.unplaced.append(job)
            return
        r = self.replicas[self.policy(job.prefix, views)]
        job.replicas.append(r.id)
        job.work = self.uncached_tokens(r, job)
        r.queue.append(job)
        self.start_next(r)

    def on_return(self, r: Replica):
        """The replica rejoins: alive, listed, empty."""
        r.alive = r.listed = True
        self.back_s.append((r.id, self.now))
        waiting, self.unplaced = self.unplaced, []
        for j in waiting:
            self.route(j)

    # ---- yours -------------------------------------------------------------------------

    def uncached_tokens(self, r: Replica, job: Job) -> int:
        """Tokens that r must prefill for job, given what r.cache holds now."""
        return job.other_tokens + (0 if job.prefix in r.cache else job.prefix_tokens)

    def start_next(self, r: Replica):
        """Start the next queued prefill, if r is alive and idle and has one.

        Set r.running and job.cached, then schedule on_prefill_done(r, job, epoch, start_s, tokens)
        with self.at. epoch is r.epoch now. The cache is read now, not when the job was queued.
        """
        if not r.alive or r.running or not r.queue:
            return
        job = r.running = r.queue.popleft()
        job.cached = job.prefix in r.cache
        tokens = self.uncached_tokens(r, job)
        end = self.now + tokens / self.cfg.prefill_tokens_per_s * r.slowdown
        self.at(end, self.on_prefill_done, r, job, r.epoch, self.now, tokens)

    def on_prefill_done(self, r: Replica, job: Job, epoch: int, start_s: float, tokens: int):
        """The first token of this attempt exists. Decode the rest and start the next prefill.

        - Ignore the event when it was scheduled before a fault of r.
        - Append (r.id, start_s, now, tokens) to prefill_log.
        - Put the prefix in r.cache as most recent; keep at most cache_prefixes entries.
        - Set job.first_s only if the client has not seen a token yet.
        - This prefill produced one output token. The others follow at tpot_s * slowdown.
          Register the job in r.decoding and schedule on_decode_done(r, job, epoch).
        """
        if epoch != r.epoch:
            return
        self.prefill_log.append((r.id, start_s, self.now, tokens))
        r.running = None
        r.cache[job.prefix] = True
        r.cache.move_to_end(job.prefix)
        while len(r.cache) > self.cfg.cache_prefixes:
            r.cache.popitem(last=False)
        if job.first_s is None:
            job.first_s = self.now
        job.decode_start_s, job.decode_tpot_s = self.now, self.cfg.tpot_s * r.slowdown
        r.decoding[job.rid] = job
        self.at(self.now + (job.output_left - 1) * job.decode_tpot_s, self.on_decode_done, r, job, epoch)
        self.start_next(r)

    def on_decode_done(self, r: Replica, job: Job, epoch: int):
        """The last token exists. Set finish_s and forget the job, unless a fault came first."""
        if epoch == r.epoch:
            job.finish_s = self.now
            del r.decoding[job.rid]

    def on_fault(self, r: Replica):
        """r stops now. Everything that lived in its memory is gone.

        A fault on a replica that is already down does nothing.
        Now: r is not alive, its epoch grows, its cache is empty, and no job runs or decodes there.
        For each decoding job, count the tokens the client already has: they move from
        output_left to other_tokens, because their KV must be prefilled again.
        A token that appears exactly at the fault time counts as delivered.
        Schedule on_detected(r, lost) after detect_s, and on_return(r) after reload_s more.
        `lost` is the running job and the decoding jobs, sorted by rid. The queue stays: the
        router can still add to it until detection.
        """
        if not r.alive:
            return
        r.alive, r.epoch = False, r.epoch + 1
        r.cache.clear()
        lost = list(r.decoding.values())
        for j in lost:
            done = min(j.output_left - 1, 1 + int((self.now - j.decode_start_s) / j.decode_tpot_s + 1e-9))
            j.output_left -= done
            j.other_tokens += done
        if r.running:
            lost.append(r.running)
        r.running = None
        r.decoding.clear()
        self.at(self.now + self.cfg.detect_s, self.on_detected, r, sorted(lost, key=lambda j: j.rid))
        self.at(self.now + self.cfg.detect_s + self.cfg.reload_s, self.on_return, r)

    def on_detected(self, r: Replica, lost: list):
        """Provided. Delist r and route its jobs again: lost first, then its queue."""
        r.listed = False
        again = lost + list(r.queue)
        r.queue.clear()
        for j in again:
            self.route(j)
