"""One spoken session, frame by frame: playout, room, echo canceller, VAD, controller. Provided.

The loop is closed: what the agent plays reaches the microphone, and what the microphone hears
can stop the agent. The loudspeaker recording is kept, so the heard words are known exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from aec import EchoCanceller
from bugged_playout import Playout
from controller import SPEAKING, BargeInConfig, BargeInController
from heard import heard_words, stop_terms
from scene import FRAME, FRAME_MS, RATE, WORD_LIKE, Room, Step, is_speech, make_sound

CANCEL_MS = 60                       # stop signal: server to client
BUFFER_MS = 400                      # audio waiting in the client
WORD_MS = 300                        # assumed: one transcribed word per 300 ms of speech-like sound


@dataclass
class ReplyLog:
    label: str
    events: list = field(default_factory=list)       # (ms, action)
    false_stops: int = 0                             # stops while no real interruption was going on
    stop: dict | None = None                         # stop_terms of the real interruption
    missed: bool = False                             # a real interruption did not stop the reply
    heard_by_history: int = 0
    heard_on_recording: int = 0
    played_ms: float = 0.0
    orphan_ms: float = 0.0                           # generation that ran after the reply was dead
    completed: bool = False


def run_session(script: list[Step], config: BargeInConfig, room: Room = Room(), aec: bool = True,
                flush: bool = True, seed: int = 0, double_talk_ratio: float | None = 1.0) -> list[ReplyLog]:
    rng = np.random.default_rng(seed)
    path, canceller = room.response(), EchoCanceller(double_talk_ratio=double_talk_ratio)
    speaker = np.zeros(len(path) - 1)                # recent loudspeaker samples
    controller, now, logs = BargeInController(config), 0.0, []
    for step in script:
        begin, log = now, ReplyLog(step.label)
        logs.append(log)
        sounds = [(kind, begin + at, make_sound(rng, kind)) for kind, at in step.sounds]
        real = next((at for kind, at, _ in sounds if kind == "interrupt"), None)
        quiet_after = max([at + len(x) * 1000 / RATE for _, at, x in sounds], default=0.0)
        play = Playout(step.reply.audio, now, BUFFER_MS, flush)
        controller.reply_started()
        generating, dead_at, pending, talk_ms, gap_ms = True, None, None, 0.0, 0.0
        pause_sent = pause_arrived = silent_at = None
        while True:
            if pending is not None and now >= pending:
                play.stop(now)
                pause_arrived, pending = now, None
            before = play.cursor
            out = play.next_frame(now)
            if play.cursor == before and pause_arrived is not None and silent_at is None:
                silent_at = now
                if real is not None and pause_sent > real and log.stop is None:
                    log.stop = stop_terms(real, pause_sent, pause_arrived, silent_at)
            user, wordlike = np.zeros(FRAME), False
            for kind, at, x in sounds:
                i = int((now - at) * RATE / 1000)
                if 0 <= i < len(x):
                    piece = x[i:i + FRAME]
                    user[:len(piece)] += piece
                    wordlike |= kind in WORD_LIKE
            speaker = np.concatenate([speaker, out])[-(len(path) - 1 + FRAME):]
            mic = np.convolve(speaker, path, "valid") + user + rng.normal(0, 0.002, FRAME)
            clean = canceller.process(out, mic) if aec else mic
            now += FRAME_MS
            speech = is_speech(clean)
            echo_only = speech and not is_speech(user)
            if speech and (wordlike or echo_only):   # an echo of speech is transcribed too
                talk_ms, gap_ms = talk_ms + FRAME_MS, 0.0
            else:
                gap_ms += FRAME_MS
                talk_ms = 0.0 if gap_ms >= 500 else talk_ms
            actions = controller.push(now, speech, int(talk_ms // WORD_MS))
            for action in actions:
                log.events.append((now - begin, action))
                if action == "pause":
                    pause_sent, pending = now, now + CANCEL_MS
                    pause_arrived = silent_at = None
                    log.false_stops += real is None or not real < now <= real + 1400
                elif action == "resume":
                    pending = None
                    play.go_on(now)
                elif action == "cancel":
                    generating = False
                elif action == "truncate":
                    dead_at = now
            if generating and now - begin >= step.reply.generation_ms:
                generating = False
            if dead_at is not None and generating:
                log.orphan_ms += FRAME_MS
            drained = play.finished or (dead_at is not None and not play.playing)
            if drained and now >= quiet_after + 400 and controller.state != "PAUSED":
                break
        # The client reports t_played; the history is cut with it. The recording is the truth.
        log.completed = play.finished and dead_at is None
        log.heard_by_history = heard_words(step.reply.word_ends, play.played_ms(now if silent_at is None else silent_at))
        if log.completed:
            log.heard_by_history = len(step.reply.word_ends)
        log.played_ms = min(play.cursor, len(play.audio)) * 1000 / RATE
        log.heard_on_recording = heard_words(step.reply.word_ends, log.played_ms)
        log.missed = real is not None and log.stop is None and real < begin + log.played_ms
        controller.reply_finished()
        now += 600                                   # the user's side of the conversation
    return logs
