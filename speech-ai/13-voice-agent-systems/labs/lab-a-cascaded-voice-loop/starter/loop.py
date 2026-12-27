"""The cascaded voice loop: mic -> VAD -> endpointer -> ASR -> LLM -> TTS -> playout.

You write the endpointer, the chunker and `run_turn`. All times are ms on `vclock.now_ms()`.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field

from services import Services, Turn, is_speech
from vclock import now_ms

# In the order in which they happen in one turn.
EVENTS = ("user_end", "heard_end", "endpoint", "asr_final", "first_token", "first_chunk",
          "first_audio", "client_audio", "played")


@dataclass(frozen=True)
class Config:
    tau_ms: float = 500.0            # silence timeout
    chunk_policy: str = "sentence"   # or "clause"
    tts_streaming: bool = True


@dataclass
class Trace:
    """One turn. Events:

    user_end      end of the last speech window, on the device
    heard_end     that window arrives at the server
    endpoint      the endpointer fires
    asr_final     the final transcript is ready
    first_token   first LLM token
    first_chunk   the first speakable chunk is handed to TTS
    first_audio   first TTS audio at the server
    client_audio  that audio reaches the client
    played        the first sample is heard
    """
    turn_id: int
    t: dict = field(default_factory=dict)
    cut: bool = False                # the endpoint fired before the user had finished
    audio_ms: float = 0.0            # all reply audio that TTS produced


class Endpointer:
    """Fires once, when `tau_ms` of non-speech has passed since the last speech window."""

    def __init__(self, tau_ms: float):
        self.tau_ms = tau_ms
        self.last_speech_end: float | None = None
        self.fired = False

    def push(self, window_end_ms: float, speech: bool) -> bool:
        """Take one VAD decision. True exactly once, when the turn is judged to be over.

        Silence before the first speech never fires. A pause equal to tau fires.
        """
        raise NotImplementedError("HINT: keep the end time of the last speech window. How much silence lies between it and this window's end?")


class Chunker:
    """Groups LLM tokens into speakable chunks.

    "sentence" ends a chunk after a token that ends in . ? or !
    "clause" also ends it after , ; or :
    A boundary needs one token of lookahead ("3." may be the start of "3.5"), so the chunk is
    released when the NEXT token arrives, or at the end of the stream.
    """

    def __init__(self, policy: str):
        self.marks = {"sentence": ".?!", "clause": ".?!,;:"}[policy]
        self.buffer: list = []

    def push(self, token: str) -> list | None:
        """Add a token. Return the chunk that this token completes, or None."""
        raise NotImplementedError("HINT: look at the token that is already last in the buffer, not at the one that just arrived.")

    def finish(self) -> list | None:
        """The stream ended: return what is left, or None if nothing is left."""
        raise NotImplementedError("HINT: hand over the rest once, and leave the buffer empty.")


async def run_turn(turn: Turn, services: Services, config: Config) -> Trace:
    """Run one turn to the end of the reply and return its trace.

    - Read `services.mic` until the endpointer fires. If the user had not finished
      (`user_end` is before `turn.true_end_ms`), set `cut`, and return without a reply.
    - Then finalize ASR and start the LLM. TTS must start on the first chunk while the LLM is
      still writing the rest, and the first audio must go out while later chunks are made.
    - Speak chunks in order. Add every piece of audio to `trace.audio_ms`.
    - If this coroutine is cancelled, or if one stage raises, no LLM or TTS stream may keep
      running. An error must reach the caller.
    """
    raise NotImplementedError("HINT: after the endpoint you need two concurrent tasks with an asyncio.Queue of chunks between them. Mark each event with now_ms(). What must happen to both tasks if this one is cancelled?")
