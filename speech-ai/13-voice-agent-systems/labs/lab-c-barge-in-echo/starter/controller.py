"""The barge-in controller: when to stop, when to resume, what to cancel. You write `push`."""
from __future__ import annotations

from dataclasses import dataclass

from scene import FRAME_MS

LISTENING, SPEAKING, PAUSED = "LISTENING", "SPEAKING", "PAUSED"


@dataclass(frozen=True)
class BargeInConfig:
    min_duration_ms: float = 200.0
    min_words: int = 0
    resume: bool = True              # treat a wordless interruption as false and go on
    false_timeout_ms: float = 2000.0


class BargeInController:
    """Fed once per frame. Returns actions for the session, in this order when several apply:

    "pause"     stop playout; the rest of the reply may still be needed
    "resume"    play the rest of the reply
    "cancel"    stop the LLM and TTS streams of this reply; nobody will hear more of it
    "truncate"  write the heard words into the history
    """

    def __init__(self, config: BargeInConfig):
        self.config, self.state = config, LISTENING
        self.onset: float | None = None              # start of the current run of speech frames
        self.last_speech = 0.0

    def reply_started(self) -> None:
        self.state, self.onset = SPEAKING, None

    def reply_finished(self) -> None:
        self.state, self.onset = LISTENING, None

    def push(self, now: float, speech: bool, words: int) -> list[str]:
        """One frame that ended at `now`. words: transcribed so far in this user utterance.

        SPEAKING: a run is unbroken speech frames, and its first frame counts in full. When the
          run is at least min_duration_ms long and words >= min_words: "pause". If `resume` is on,
          go to PAUSED. If it is off, the interruption is final: also "cancel" and "truncate".
        PAUSED: the first transcribed word (or min_words, if larger) makes the interruption
          real: "cancel", "truncate". Otherwise, after false_timeout_ms without a speech
          frame: "resume".
        LISTENING: nothing to do.
        """
        raise NotImplementedError("HINT: write one branch per state. A run of speech needs its start time, and PAUSED needs the time of the last speech frame.")
