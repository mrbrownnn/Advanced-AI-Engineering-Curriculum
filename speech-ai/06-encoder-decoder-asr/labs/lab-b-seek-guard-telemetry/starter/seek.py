"""cut one window's tokens into segments and move the window (Lesson 6.5). You write this file."""
from __future__ import annotations

from dataclasses import dataclass

from toy_longform import EOT, FRAMES_PER_POSITION, TIMESTAMP_BEGIN


@dataclass(frozen=True)
class Cut:
    segments: list[tuple[float, float, tuple[int, ...]]]  # start s, end s (window time), text ids
    advance: int                                          # mel frames to add to seek


def cut_window(tokens: list[int], window_frames: int) -> Cut:
    """Apply the seek rule. `tokens` excludes the prefix and EOT.

    1. If two timestamp tokens stand next to each other, cut segments there. Each cut
       segment is `<|start|> text <|end|>`.
       a. When the output ends with a single timestamp (text, then one timestamp), the
          last segment is complete too, and the whole window is consumed.
       b. Otherwise what follows the last pair is unfinished: drop it and advance to the
          end time of the last complete segment.
    2. With no such pair there is one segment with all the text, and the whole window is
       consumed. It starts at the first timestamp, or 0 when there is none. It ends at the
       last timestamp when that is later than the start, otherwise at the window end.
    Segments without text ids are left out. An empty output has no segments.
    window_frames is 3000, or less for the last window of a file.
    """
    raise NotImplementedError("HINT: Find the adjacent pairs first. Then ask how the output ends.")
