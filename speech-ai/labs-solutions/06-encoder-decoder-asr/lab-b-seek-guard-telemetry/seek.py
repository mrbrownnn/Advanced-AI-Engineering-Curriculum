"""Reference: cut one window's tokens into segments and move the window (Lesson 6.5). You write this file."""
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
    is_ts = [i >= TIMESTAMP_BEGIN for i in tokens]
    seconds = lambda i: round((i - TIMESTAMP_BEGIN) * 0.02, 2)
    pairs = [k for k in range(1, len(tokens)) if is_ts[k] and is_ts[k - 1]]
    advance, segments = window_frames, []
    if pairs:
        cuts = list(pairs)
        if is_ts[-1] and not is_ts[-2]:
            cuts.append(len(tokens))
        else:
            advance = (tokens[pairs[-1] - 1] - TIMESTAMP_BEGIN) * FRAMES_PER_POSITION
        for a, b in zip([0] + cuts, cuts):
            piece = tokens[a:b]
            segments.append((seconds(piece[0]), seconds(piece[-1]), tuple(i for i in piece if i < EOT)))
    elif tokens:
        times = [seconds(i) for i, t in zip(tokens, is_ts) if t]
        start = times[0] if times else 0.0
        end = times[-1] if times and times[-1] > start else window_frames / 100
        segments.append((start, end, tuple(i for i in tokens if i < EOT)))
    return Cut([s for s in segments if s[2]], advance)
