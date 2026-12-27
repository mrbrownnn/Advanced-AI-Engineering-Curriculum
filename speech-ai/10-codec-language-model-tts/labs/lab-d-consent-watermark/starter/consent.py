"""The consent record and the release gate (Lesson 10.6). You write the TODOs.

Times are seconds since the epoch and are always passed in; nothing here reads a clock.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ConsentRecord:
    voice_id: str
    owner_verified_by: str              # how the voice owner's identity was checked; "" if it was not
    products: frozenset[str]            # scope: where the voice may be used
    languages: frozenset[str]           # scope: what it may speak
    expires_at: float                   # consent is valid strictly before this time
    prompt_sha256: str                  # the only enrolment recording that may be used
    message: tuple[int, ...]            # watermark message bound to this voice and model
    revoked_at: float | None = None     # consent ends at this time


@dataclass(frozen=True)
class Request:
    voice_id: str
    product: str
    language: str
    prompt_audio: bytes


def audio_hash(audio: bytes) -> str:
    """Provided."""
    return hashlib.sha256(audio).hexdigest()


REASONS = ("no_record", "owner_not_verified", "expired", "revoked", "product_out_of_scope",
           "language_out_of_scope", "prompt_mismatch")


def denial_reasons(request: Request, registry: dict[str, ConsentRecord], now: float) -> list[str]:
    """Every reason to refuse, in the order of REASONS; [] means allowed.

    Report all reasons, not only the first. Without a record, "no_record" is the only one.
    A revocation dated in the future does not apply yet.
    """
    raise NotImplementedError("HINT: one yes-or-no question per field of the record. What happens exactly at expires_at?")


def run_job(request: Request, registry: dict[str, ConsentRecord], clock, synthesise, embed, verify, log: list):
    """Generate, watermark, verify and release one clip. Return the audio, or None if refused.

    Order of work:
      1. check consent; refuse with stage "request" before any synthesis
      2. audio = embed(synthesise(request), record.message)
      3. verify(audio, record.message) must be true, else refuse: stage "watermark",
         reasons ["watermark_not_verified"]
      4. check consent again with a fresh clock() reading, because a job can wait for hours;
         refuse with stage "delivery"
      5. release with stage "released", reasons []
    Append exactly one entry per job to log: {"time", "voice_id", "product", "language",
    "prompt_sha256", "stage", "reasons"}; time is the clock reading of the last consent check.
    The registry may change while the job runs. Keep audio and prompt out of the log.
    """
    raise NotImplementedError("HINT: follow the numbered steps. Which facts can change between step 1 and step 4?")
