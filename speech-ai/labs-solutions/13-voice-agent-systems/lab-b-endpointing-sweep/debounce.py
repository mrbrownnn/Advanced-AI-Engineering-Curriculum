"""From windows to speech segments: the four-state debouncer of Lesson 13.2. You write the TODOs."""
from __future__ import annotations

from dataclasses import dataclass

from traffic import WINDOW_MS

QUIET, STARTING, SPEAKING, STOPPING = "QUIET", "STARTING", "SPEAKING", "STOPPING"


@dataclass(frozen=True)
class VadParams:
    confidence: float = 0.7
    min_volume: float = 0.6
    start_secs: float = 0.2
    stop_secs: float = 0.2

    @property
    def start_windows(self) -> int:
        return windows_needed(self.start_secs)

    @property
    def stop_windows(self) -> int:
        return windows_needed(self.stop_secs)


def windows_needed(seconds: float) -> int:
    """How many windows a debounce setting really means: rounded to nearest, at least 1."""
    return max(1, round(seconds * 1000 / WINDOW_MS))


class Debouncer:
    """The state machine at the pinned pipecat commit, fed one window at a time."""

    def __init__(self, params: VadParams):
        self.params, self.state, self.count = params, QUIET, 0

    def push(self, confidence: float, volume: float) -> str:
        """Take one window and return the new state.

        A window is speech if confidence AND volume reach their thresholds (>=).
        Entering STARTING or STOPPING counts that window as number 1. A single window of the
        other kind sends STARTING back to QUIET, and STOPPING back to SPEAKING. When the count
        reaches start_windows (stop_windows), the state becomes SPEAKING (QUIET) at once.
        """
        speech = confidence >= self.params.confidence and volume >= self.params.min_volume
        if speech:
            if self.state in (QUIET, STARTING):
                self.count = self.count + 1 if self.state == STARTING else 1
                self.state = SPEAKING if self.count >= self.params.start_windows else STARTING
            else:
                self.state = SPEAKING
        else:
            if self.state in (SPEAKING, STOPPING):
                self.count = self.count + 1 if self.state == STOPPING else 1
                self.state = QUIET if self.count >= self.params.stop_windows else STOPPING
            else:
                self.state = QUIET
        return self.state


@dataclass(frozen=True)
class Segment:
    """One stretch of detected speech, in ms from the start of the turn.

    start, end: where the speech was (end = end of its last speech window)
    speaking_at, quiet_at: when the debouncer DECLARED the start and the stop, always later
    """
    start: float
    end: float
    speaking_at: float
    quiet_at: float


def segments(windows, params: VadParams) -> list[Segment]:
    """Run a fresh debouncer over (confidence, volume) windows.

    Window i covers [i, i+1] * WINDOW_MS and its decision exists at the end of the window.
    A segment that is still open at the end of the stream is dropped.
    """
    machine, out = Debouncer(params), []
    previous, start, end, speaking_at = QUIET, 0.0, 0.0, None
    for i, (confidence, volume) in enumerate(windows):
        state, now = machine.push(confidence, volume), (i + 1) * WINDOW_MS
        if previous == QUIET and state in (STARTING, SPEAKING):
            start, speaking_at = i * WINDOW_MS, None
        if state == SPEAKING:
            end = now
            speaking_at = speaking_at or now
        if state == QUIET and previous in (STOPPING, SPEAKING):
            out.append(Segment(start, end, speaking_at, now))
        previous = state
    return out


def pauses(segs: list[Segment]) -> list[float]:
    """Silences between consecutive segments: start of the next minus end of this one."""
    return [b.start - a.end for a, b in zip(segs, segs[1:])]
