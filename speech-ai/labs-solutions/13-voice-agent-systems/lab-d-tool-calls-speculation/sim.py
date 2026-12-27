"""Event simulator for one utterance: detectors, LLM, tool, gate and loudspeaker. Provided: read it."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from controller import Policy, TurnController
from gate import Frame, SpeculationGate
from scripts import Times, Utterance

FILLER_MS = 1000
AUDIO_FRAMES = 4                     # 250 ms each


@dataclass
class TurnLog:
    uid: int
    category: str
    needs_tool: bool
    end: float
    wanted: str | None
    events: list = field(default_factory=list)       # (ms, what)
    eager: int = 0                                   # early inferences started
    released: int = 0                                # early inferences whose work was used
    guesses_confirmed: int = 0                       # early inferences whose turn was then confirmed
    confirmed_but_cancelled: int = 0                 # of those, already stopped by the tool rule
    tool_calls: list = field(default_factory=list)   # start times
    bookings: list = field(default_factory=list)     # (ms, city) that became real
    first_response: float | None = None              # any agent sound after the user's real end
    answer: float | None = None                      # the final reply, after the user's real end
    withdrawn_audio: int = 0                         # frames played for a transcript that was withdrawn
    overlap_ms: float = 0.0                          # agent sound while the user spoke


class _Run:
    def __init__(self, u: Utterance, policy: Policy, times: Times):
        self.u, self.policy, self.times = u, policy, times
        self.queue, self.seq, self.now = [], 0, 0.0
        self.gate, self.control = SpeculationGate(), TurnController(policy)
        self.log = TurnLog(u.uid, u.category, u.needs_tool, u.end, u.wanted)
        self.city, self.unheard = None, set()
        self.inference = self.tool = None            # dicts with an "alive" flag
        self.ids = 0
        self.guess = None                            # the open provisional end of turn, if any
        self.played = []                             # (start, end, response) at the user's ear
        self.dead_responses = set()

    def at(self, when, action, *args):
        self.seq += 1
        heapq.heappush(self.queue, (when, self.seq, action, args))

    def run(self) -> TurnLog:
        t, speech = self.times, self.u.speech
        for i, (start, end, _) in enumerate(speech):
            back = speech[i + 1][0] + t.notice if i + 1 < len(speech) else float("inf")
            if i:
                self.at(start + t.notice, self.user_back, i)
            self.at(end, self.heard, i)
            for wait, action in ((t.eager, self.eager), (t.confirm, self.confirmed)):
                if end + wait + t.asr < back:
                    self.at(end + wait + t.asr, action, i)
        while self.queue:
            self.now, _, action, args = heapq.heappop(self.queue)
            action(*args)
        return self.finish()

    # what the user does
    def user_back(self, i):
        if self.policy.mute and self.tool and self.tool["alive"]:
            self.unheard.add(i)
            self.note("speech ignored: muted")
            return
        self.guess = None
        self.do(self.control.on_user_back())

    def heard(self, i):
        if i not in self.unheard and self.u.speech[i][2]:
            self.city = self.u.speech[i][2]

    def eager(self, i):
        if i not in self.unheard and self.u.eager[i]:
            self.do(self.control.on_eager())

    def confirmed(self, i):
        if i not in self.unheard:
            if self.guess:
                self.log.guesses_confirmed += 1
                self.log.confirmed_but_cancelled += self.guess == "cancelled"
                self.guess = None
            self.do(self.control.on_confirmed())

    # commands of the controller
    def do(self, commands):
        for c in commands:
            self.note(c)
            getattr(self, "do_" + c)()

    def do_infer_early(self):
        self.log.eager += 1
        self.guess = "alive"
        self.gate.begin_speculation()
        self.start_pass(self.times.first_pass, early=True)

    def do_infer(self):
        self.start_pass(self.times.first_pass, early=False)

    def do_confirm(self):
        if self.inference:
            self.inference["early"] = False
        self.log.released += 1
        self.play(self.gate.confirm())

    def do_drop(self):
        x = self.inference
        if x and x["alive"]:
            x["alive"] = False
            self.dead_responses.add(x["id"])
            if x["early"]:
                self.guess = self.guess and "cancelled"
            self.play(self.gate.cancel())
            if x["started"] and not x["ended"]:
                self.play(self.gate.push(Frame("end", x["id"])))

    def do_run_tool(self):
        t = self.times
        self.tool = {"alive": True, "city": self.inference["city"]}
        self.log.tool_calls.append(self.now)
        begin = self.now + (t.tool if t.tool_fails_once else 0)
        self.at(begin + t.effect_at * t.tool, self.effect, self.tool)
        self.at(begin + t.tool, self.tool_done, self.tool)

    def do_cancel_tool(self):
        if self.tool:
            self.tool["alive"] = False

    def do_filler(self):
        self.sound(FILLER_MS, "filler")

    # the services
    def start_pass(self, wait, early, second=False):
        self.ids += 1
        x = self.inference = {"id": self.ids, "alive": True, "early": early, "city": self.city, "called": False,
                              "started": False, "ended": False}
        if self.u.needs_tool and self.city and not second:   # without a city it asks for one
            self.at(self.now + wait, self.call_ready, x)
        else:
            self.at(self.now + wait, self.emit, x, "start")
            first = self.now + wait + self.times.chunk + self.times.ttfa
            for k in range(AUDIO_FRAMES):
                self.at(first + 40 * k, self.emit, x, "audio")
            self.at(first + 40 * AUDIO_FRAMES, self.emit, x, "end")

    def call_ready(self, x):
        if x["alive"]:
            x["called"] = True
            self.do(self.control.on_tool_call())

    def effect(self, tool):
        if tool["alive"]:
            self.log.bookings.append((self.now, tool["city"]))
            self.note(f"booked {tool['city']}")

    def tool_done(self, tool):
        if tool["alive"]:
            tool["alive"] = False
            self.do(self.control.on_tool_done())
            early = self.inference["early"]
            if early:
                self.gate.begin_speculation()
            self.start_pass(self.times.second_pass, early, second=True)

    def emit(self, x, kind):
        if x["alive"]:
            x["started"] |= kind == "start"
            x["ended"] |= kind == "end"
            self.play(self.gate.push(Frame(kind, x["id"])))

    # the loudspeaker
    def play(self, frames):
        for f in frames:
            if f.kind == "audio":
                self.log.withdrawn_audio += f.response in self.dead_responses
                self.sound(250, f.response)

    def sound(self, ms, response):
        start = self.now + self.times.network + self.times.playout
        if self.played and self.played[-1][2] == response:
            start = max(start, self.played[-1][1])
        self.played.append((start, start + ms, response))

    def note(self, what):
        self.log.events.append((round(self.now, 1), what))

    def finish(self):
        log, end = self.log, self.u.end
        after = [(a, r) for a, _, r in self.played if a >= end]
        log.first_response = min((a for a, _ in after), default=None)
        final = self.inference["id"] if self.inference and self.inference["alive"] else None
        log.answer = min((a for a, _, r in self.played if r == final), default=None)
        log.overlap_ms = sum(max(0.0, min(b, e) - max(a, s)) for a, b, _ in self.played for s, e, _ in self.u.speech)
        for name in ("first_response", "answer"):
            if getattr(log, name) is not None:
                setattr(log, name, getattr(log, name) - end)
        return log


def run_utterance(u: Utterance, policy: Policy, times: Times = Times()) -> TurnLog:
    """Play one utterance. first_response and answer are ms after the user's real end of speech."""
    return _Run(u, policy, times).run()
