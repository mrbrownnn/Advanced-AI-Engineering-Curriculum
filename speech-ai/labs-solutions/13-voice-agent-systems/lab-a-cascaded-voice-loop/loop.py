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
        if speech:
            self.last_speech_end = window_end_ms
        if self.fired or self.last_speech_end is None:
            return False
        self.fired = window_end_ms - self.last_speech_end >= self.tau_ms
        return self.fired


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
        done = None
        if self.buffer and self.buffer[-1][-1] in self.marks:
            done, self.buffer = self.buffer, []
        self.buffer.append(token)
        return done

    def finish(self) -> list | None:
        """The stream ended: return what is left, or None if nothing is left."""
        done, self.buffer = self.buffer, []
        return done or None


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
    trace, endpointer = Trace(turn.turn_id), Endpointer(config.tau_ms)
    t = trace.t
    async with aclosing(services.mic(turn)) as mic:
        async for window_end, audio in mic:
            speech = is_speech(audio)
            if speech:
                t["user_end"], t["heard_end"] = window_end, now_ms()
            if endpointer.push(window_end, speech):
                t["endpoint"] = now_ms()
                break
    if t["user_end"] < turn.true_end_ms:
        trace.cut = True
        return trace
    await services.asr_finalize(turn)
    t["asr_final"] = now_ms()

    chunks: asyncio.Queue = asyncio.Queue()

    async def write():
        chunker = Chunker(config.chunk_policy)
        async with aclosing(services.llm(turn)) as stream:
            async for token in stream:
                t.setdefault("first_token", now_ms())
                hand_over(chunker.push(token))
        hand_over(chunker.finish())
        chunks.put_nowait(None)

    def hand_over(chunk):
        if chunk:
            t.setdefault("first_chunk", now_ms())
            chunks.put_nowait(chunk)

    async def play_first():
        await services.downlink()
        t["client_audio"] = now_ms()
        await services.playout_fill()
        t["played"] = now_ms()

    async def speak():
        player = None
        try:
            while (chunk := await chunks.get()) is not None:
                async with aclosing(services.tts(turn, chunk, config.tts_streaming)) as audio:
                    async for ms in audio:
                        if player is None:
                            t["first_audio"] = now_ms()
                            player = asyncio.create_task(play_first())
                        trace.audio_ms += ms
            if player:
                await player
        finally:
            if player:
                player.cancel()

    tasks = [asyncio.create_task(write()), asyncio.create_task(speak())]
    try:
        await asyncio.gather(*tasks)       # raises the first error
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return trace
