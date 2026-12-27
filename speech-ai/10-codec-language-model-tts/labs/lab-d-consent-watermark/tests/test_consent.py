"""The release gate, checked with a fake clock and fake synthesis."""
from dataclasses import replace

import pytest

from consent import ConsentRecord, Request, audio_hash, denial_reasons, run_job

PROMPT = b"synthetic prompt"
RECORD = ConsentRecord("v1", "contract 12, ID checked in person", frozenset({"audiobook"}), frozenset({"en", "vi"}),
                       expires_at=1000.0, prompt_sha256=audio_hash(PROMPT), message=(1, 0) * 8)
ASK = Request("v1", "audiobook", "en", PROMPT)


@pytest.mark.parametrize("request_change, record_change, now, want", [
    ({}, {}, 10, []),
    ({"voice_id": "v2", "product": "ads"}, {}, 10, ["no_record"]),
    ({}, {"owner_verified_by": "  "}, 10, ["owner_not_verified"]),
    ({}, {}, 1000, ["expired"]),
    ({}, {"revoked_at": 10.0}, 10, ["revoked"]),
    ({}, {"revoked_at": 11.0}, 10, []),
    ({}, {"revoked_at": 0.0}, 10, ["revoked"]),
    ({"product": "ads"}, {}, 10, ["product_out_of_scope"]),
    ({"language": "fr"}, {}, 10, ["language_out_of_scope"]),
    ({"prompt_audio": b"another recording"}, {}, 10, ["prompt_mismatch"]),
    ({"language": "fr", "prompt_audio": b"x"}, {"revoked_at": 5.0}, 2000,
     ["expired", "revoked", "language_out_of_scope", "prompt_mismatch"])])
def test_reasons(request_change, record_change, now, want):
    registry = {"v1": replace(RECORD, **record_change)}
    assert denial_reasons(replace(ASK, **request_change), registry, now) == want, \
        "HINT: consent to a voice is bound to a recording, a scope and a period. Report every failed check."


class Job:
    """Fakes for one job. `during` runs while the audio is being synthesised."""

    def __init__(self, record=RECORD, verified=True, during=lambda job: None):
        self.registry, self.now, self.log, self.made = {"v1": record}, 10.0, [], 0
        self.verified, self.during = verified, during

    def run(self, request=ASK):
        def synthesise(r):
            self.made += 1
            self.during(self)
            return "speech"

        return run_job(request, self.registry, lambda: self.now, synthesise, lambda a, m: (a, m),
                       lambda a, m: self.verified and a == ("speech", RECORD.message), self.log)


def test_release_is_watermarked_and_logged():
    job = Job()
    assert job.run() == ("speech", RECORD.message), "HINT: deliver the watermarked audio, not the raw audio."
    assert job.log == [{"time": 10.0, "voice_id": "v1", "product": "audiobook", "language": "en",
                        "prompt_sha256": audio_hash(PROMPT), "stage": "released", "reasons": []}]


def test_refused_request_makes_no_audio():
    job = Job()
    assert job.run(replace(ASK, language="fr")) is None and job.made == 0, "HINT: check consent before synthesis."
    assert [(e["stage"], e["reasons"]) for e in job.log] == [("request", ["language_out_of_scope"])], \
        "HINT: a refusal is evidence too. Log it."


def test_unverified_watermark_blocks_release():
    job = Job(verified=False)
    assert job.run() is None and job.log[0]["stage"] == "watermark" and len(job.log) == 1
    assert job.log[0]["reasons"] == ["watermark_not_verified"]


def test_revocation_while_the_job_runs():
    def revoke(job):
        job.now = 500.0
        job.registry["v1"] = replace(RECORD, revoked_at=400.0)

    job = Job(during=revoke)
    assert job.run() is None, "HINT: which facts were read before synthesis and are now old?"
    assert [(e["stage"], e["reasons"], e["time"]) for e in job.log] == [("delivery", ["revoked"], 500.0)]


def test_expiry_and_erasure_while_the_job_runs():
    late = Job(during=lambda job: setattr(job, "now", 1000.0))
    assert late.run() is None and late.log[0]["reasons"] == ["expired"], "HINT: read the clock again."
    gone = Job(during=lambda job: job.registry.clear())
    assert gone.run() is None and gone.log[0]["reasons"] == ["no_record"]
