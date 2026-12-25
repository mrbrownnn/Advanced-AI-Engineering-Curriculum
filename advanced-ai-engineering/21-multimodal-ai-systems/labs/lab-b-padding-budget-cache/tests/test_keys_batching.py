import pytest

import batching
import cache_keys as ck

CHANGES = {"processor_config": {"max_pixels": 12845056, "patch": 14, "merge": 2},
           "processor_code_version": "synthetic-2", "encoder_weights": "enc-b", "model": "toy-vlm-2",
           "adapter": "lora-7", "position_semantics": "mrope-v2", "tenant": "tenant-b",
           "output_shape": [2691, 16]}


@pytest.mark.parametrize("field", list(CHANGES))
def test_encoder_key_depends_on_every_field(contract, field):
    changed = {**contract, field: CHANGES[field]}
    assert ck.encoder_key(b"img", contract) != ck.encoder_key(b"img", changed), \
        f"HINT: can {field} change the embeddings or who may see them?"


def test_processor_key_scope(contract):
    base = ck.processor_key(b"img", contract)
    for field, value in CHANGES.items():
        same = ck.processor_key(b"img", {**contract, field: value}) == base
        assert same == (field not in ck.PROCESSOR_FIELDS), \
            f"HINT: over-keying loses hits, under-keying returns wrong tensors ({field})."
    assert base != ck.encoder_key(b"img", contract), "HINT: keys of different caches must not collide."


def test_keys_are_stable_and_content_bound(contract):
    assert ck.encoder_key(b"img", contract) == ck.encoder_key(b"img", dict(reversed(list(contract.items())))), \
        "HINT: dict order is not identity."
    assert ck.encoder_key(b"img", contract) != ck.encoder_key(b"imh", contract), "HINT: bind the bytes."
    assert ck._framed_hash(b"ab", b"c") != ck._framed_hash(b"a", b"bc"), "HINT: frame each part."
    with pytest.raises(KeyError):
        ck.encoder_key(b"img", {k: v for k, v in contract.items() if k != "tenant"})


def prefix(contract, media=(b"A",), offset=6, length=4, tail=0):
    tokens = [1] * offset + [99] * length + [2] * (16 - offset - length + tail)
    items = [{"media": m, "offset": offset, "length": length} for m in media]
    return ck.prefix_block_keys(tokens, items, 4, contract)


def test_prefix_keys(contract):
    a, b = prefix(contract), prefix(contract, media=(b"B",))
    assert len(a) == 4 and len(prefix(contract, tail=3)) == 4, "HINT: only full blocks are keyed."
    assert a[0] == b[0], "HINT: a block before the image is shareable."
    assert all(x != y for x, y in zip(a[1:], b[1:])), \
        "HINT: every block from the image onward must differ, though token ids are equal."
    for field in ("model", "adapter", "tenant", "position_semantics"):
        assert prefix({**contract, field: CHANGES[field]})[0] != a[0], f"HINT: {field} changes the KV."
    changed = prefix({**contract, "processor_config": CHANGES["processor_config"]})
    assert changed[0] == a[0] and changed[1] != a[1], "HINT: the processor changes image KV only."


def test_prefix_keys_bind_offset(contract):
    tokens = [99] * 8
    one = ck.prefix_block_keys(tokens, [{"media": b"A", "offset": 0, "length": 8}], 4, contract)
    two = ck.prefix_block_keys(tokens, [{"media": b"A", "offset": 1, "length": 7}], 4, contract)
    assert one[0] != two[0], "HINT: the same image at another position is not the same KV."


def test_bucket_keys():
    r = lambda m, p: {"modality": m, "positions": p, "crops": 0}
    assert batching.bucket_key(r("text", 200), "global") == batching.bucket_key(r("multi", 9000), "global")
    assert batching.bucket_key(r("image", 700), "modality") == batching.bucket_key(r("image", 2900), "modality")
    k = lambda p: batching.bucket_key(r("image", p), "modality_length")
    assert k(1999) == k(2000) != k(2001), "HINT: an edge belongs to the lower class."
    assert batching.bucket_key(r("image", 700), "modality_length") != \
        batching.bucket_key(r("multi", 700), "modality_length"), "HINT: modality still separates."
    with pytest.raises(ValueError):
        batching.bucket_key(r("text", 1), "other")


def test_verdict():
    base = {"eta_positions": 0.5, "throughput_rps": 10.0, "ttft_p99_ms": 1000.0}
    rule = {"min_eta_gain": 0.15, "max_throughput_loss": 0.05}
    good = {"eta_positions": 0.9, "throughput_rps": 9.6, "ttft_p99_ms": 900.0}
    assert batching.verdict(base, good, rule) == {"supported": True, "failed": []}, "HINT: all pass."
    bad = {"eta_positions": 0.6, "throughput_rps": 9.0, "ttft_p99_ms": 1100.0}
    assert batching.verdict(base, bad, rule)["failed"] == ["eta", "throughput", "ttft_p99"], \
        "HINT: less padding alone is not a win."
