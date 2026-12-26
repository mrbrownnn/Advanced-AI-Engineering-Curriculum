"""Lab A: identity, replay, lineage, correction, deletion (Lesson 8.1)."""
import random

import pytest

import release as R
from world import S1, S1_CORRECTED, S2, HostedParaphraser, synth_rows

HREPLAY = "HINT: which of S, C, E, R (Lesson 8.1) did two builds not share?"
HEDGE = "HINT: follow parent edges, not hashes."
HPROMOTE = "HINT: was this record removed only as a duplicate of something that is now gone?"


def make_ledger():
    store = R.SnapshotStore()
    syn = synth_rows(HostedParaphraser(), [("s1/r3", S1[2]["text"])])
    src = {"s1": store.put(S1), "s2": store.put(S2), "syn": store.put(syn)}
    return store, src


def test_content_ids_match_lesson():
    assert R.content_id("Reset the router by holding the button for 10 s.") == "d16627232a7b", \
        "HINT: SHA-256 over UTF-8 bytes, first 12 hex digits, no normalization."
    assert R.content_id("Warranty lasts 24 months.") == "4b135b6cd43c", "HINT: check encoding and slice length."
    assert len(R.content_id("Giao hàng nhanh")) == 12, "HINT: encode as UTF-8."


def test_store_is_immutable_and_content_addressed():
    store = R.SnapshotStore()
    rows = [{"id": "a", "version": 1, "text": "x"}]
    d = store.put(rows)
    rows[0]["text"] = "changed later"
    assert store.get(d)[0]["text"] == "x", "HINT: the caller still holds a reference to what you stored."
    store.get(d)[0]["text"] = "changed by reader"
    assert store.get(d)[0]["text"] == "x", "HINT: a reader must not be able to edit a snapshot."
    assert store.put([{"id": "a", "version": 1, "text": "x"}]) == d, "HINT: same bytes, same name."
    assert store.put(rows) != d, "HINT: different bytes need a different name."
    with pytest.raises(KeyError):
        store.get("0" * 64)


def test_store_detects_corruption():
    store = R.SnapshotStore()
    d = store.put(S1)
    store._blobs[d] = store._blobs[d].replace(b"12 months", b"99 months")
    with pytest.raises(R.IntegrityError):
        store.get(d)


def test_lesson_release_r1():
    store, src = make_ledger()
    r1 = R.build_release(store, src)
    assert [r["id"] for r in r1.rows] == ["s1/r1", "s1/r2", "s1/r3", "syn1"], \
        "HINT: 5 inputs, one duplicate cluster, output sorted by id."
    dup = r1.ledger["s2/r4"]
    assert (dup["status"], dup["canonical"]) == ("duplicate", "s1/r1"), "HINT: dedup keeps the lowest id."
    assert dup["raw"] == dup["normalized"] == r1.ledger["s1/r1"]["normalized"] == "758177e67701", \
        "HINT: raw hashes the text as is; normalized hashes the normalizer's output."
    assert r1.ledger["syn1"]["parents"] == ["s1/r3"], HEDGE
    assert len(r1.ledger) == 5, "HINT: the ledger also explains the records that were removed."
    assert r1.manifest["count"] == 4, "HINT: count released rows."


def test_order_of_sources_and_rows_does_not_matter():
    store, src = make_ledger()
    rows = [{"id": f"x{i}", "version": 1, "text": f"Text {i % 7}"} for i in range(40)]
    base = R.build_release(store, {**src, "x": store.put(rows)})
    for seed in range(5):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        other = R.build_release(store, {"x": store.put(shuffled), **dict(reversed(src.items()))})
        assert other.rows == base.rows, f"row order or source order leaked into the release. {HREPLAY}"
        assert other.manifest["output_sha256"] == base.manifest["output_sha256"], HREPLAY


def test_duplicate_id_across_sources_is_refused():
    store, src = make_ledger()
    with pytest.raises(ValueError):
        R.build_release(store, {**src, "s3": store.put([{"id": "s1/r2", "version": 2, "text": "other"}])})


def test_replay_and_its_failures():
    store, src = make_ledger()
    r1 = R.build_release(store, src)
    assert R.replay(store, r1.manifest) == r1, HREPLAY
    with pytest.raises(R.ReplayError):
        R.replay(store, {**r1.manifest, "output_sha256": "0" * 64})
    with pytest.raises(R.ReplayError):
        R.replay(store, {**r1.manifest, "sources": {**src, "s2": "0" * 64}})
    store._blobs[src["s1"]] = store._blobs[src["s1"]].replace(b"12 months", b"99 months")
    with pytest.raises(R.ReplayError):
        R.replay(store, r1.manifest)


def test_manifest_pins_normalizer():
    store, src = make_ledger()
    extra = store.put([{"id": "p1", "version": 1, "text": "Warranty lasts 12 months!"}])
    v1 = R.build_release(store, {**src, "p": extra}, "norm-v1")
    v2 = R.build_release(store, {**src, "p": extra}, "norm-v2")
    assert v1.manifest["count"] == 5 and v2.manifest["count"] == 4, "HINT: use the normalizer that was asked for."
    assert R.replay(store, v2.manifest) == v2, f"replay ignored the manifest's normalizer. {HREPLAY}"


def test_correction_then_deletion_4_4_2():
    store, src = make_ledger()
    r1 = R.build_release(store, src)
    r2 = R.build_release(store, {**src, "s1": store.put(S1_CORRECTED)})
    assert r2.manifest["count"] == 4 and r2.ledger["s1/r2"]["version"] == 2, "HINT: a correction is a new version."
    before = repr(r2.manifest)
    r3 = R.delete(store, r2.manifest, ["s1/r3"])
    assert r3.ids() == {"s1/r1", "s1/r2"}, f"syn1 is derived from s1/r3. {HEDGE}"
    assert r3.ledger["syn1"]["status"] == "deleted", HEDGE
    assert repr(r2.manifest) == before, "HINT: old releases stay immutable."
    assert R.replay(store, r1.manifest) == r1, "HINT: old releases stay replayable."


def test_deleting_the_canonical_record_promotes_the_duplicate():
    store, src = make_ledger()
    r2 = R.build_release(store, {**src, "s1": store.put(S1_CORRECTED)})
    out = R.delete(store, r2.manifest, ["s1/r1"])
    assert out.ids() == {"s2/r4", "s1/r2", "s1/r3", "syn1"}, HPROMOTE
    assert out.ledger["s2/r4"]["canonical"] == "s2/r4", HPROMOTE


def test_second_deletion_keeps_the_first():
    store, src = make_ledger()
    first = R.delete(store, R.build_release(store, src).manifest, ["s1/r3"])
    second = R.delete(store, first.manifest, ["s1/r1"])
    assert second.ids() == {"s2/r4", "s1/r2"}, "HINT: a later release must not bring a deleted record back."
    assert second.manifest["deleted"] == ["s1/r1", "s1/r3"], "HINT: deletions accumulate."


def random_lineage(seed, n=60):
    """Random graph; ids carry no information about creation order."""
    rng = random.Random(seed)
    ids = [f"n{i}" for i in range(n)]
    rng.shuffle(ids)
    parents = {x: rng.sample(ids[:i], min(i, rng.choice([0, 1, 1, 2]))) for i, x in enumerate(ids)}
    items = list(parents.items())
    rng.shuffle(items)
    return dict(items), rng.sample(ids, 2)


@pytest.mark.parametrize("seed", range(8))
def test_descendants_is_closed_and_minimal(seed):
    parents, roots = random_lineage(seed)
    got = R.descendants(parents, roots)
    assert set(roots) <= got, "HINT: a deleted record is itself affected."
    for rid, ps in parents.items():
        if rid not in roots:
            assert (rid in got) == any(p in got for p in ps), \
                f"{rid} with parents {ps}: a record is affected exactly when some parent is. {HEDGE}"


def test_descendants_of_unknown_or_leaf():
    assert R.descendants({"a": [], "b": ["a"]}, ["b"]) == {"b"}, "HINT: ancestors are not affected."
    assert R.descendants({"a": []}, ["zzz"]) == {"zzz"}, "HINT: an unknown root affects only itself."


def test_audit_finds_deep_survivors():
    parents = {"a": [], "b": ["a"], "c": ["b"], "d": ["c", "z"], "z": []}
    got = R.surviving_descendants({"d", "z"}, parents, {"a"})
    assert got == {"d"}, f"the links between a and d are no longer released, but d still derives from a. {HEDGE}"
    assert R.surviving_descendants({"z"}, parents, {"a"}) == set(), "HINT: z has no deleted ancestor."
    assert R.surviving_descendants({"a"}, parents, {"a"}) == {"a"}, "HINT: a deleted record that is still there counts."
