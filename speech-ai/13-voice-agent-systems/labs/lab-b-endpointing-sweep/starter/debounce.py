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
    raise NotImplementedError("HINT: windows are WINDOW_MS long. Lesson 13.2 gives the rounding rule.")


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
        raise NotImplementedError("HINT: draw the four states first. For each state, what does a speech window do, and what does a silent one do?")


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
    raise NotImplementedError("HINT: follow the state changes: QUIET to STARTING opens a segment, reaching QUIET closes it. Which window was the last one with speech?")


def pauses(segs: list[Segment]) -> list[float]:
    """Silences between consecutive segments: start of the next minus end of this one."""
    raise NotImplementedError("HINT: pair each segment with the next one.")
