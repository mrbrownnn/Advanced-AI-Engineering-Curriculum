"""Frame errors against the Lesson 7.7 example and simple identities."""
import numpy as np
import pytest

from frame_score import der, frame_errors, miss_floor


def grid(*rows):
    """One string per speaker, one character per frame."""
    return np.array([[c == "x" for c in r] for r in rows]).T[None]


def test_worked_example():
    e = frame_errors(grid("xxxx", "..xx"), grid("xx..", ".xxx"))
    assert e["miss"][0].tolist() == [0, 0, 1, 1] and e["fa"][0].tolist() == [0, 1, 0, 0], "HINT: compare the counts per frame."
    assert e["confusion"].sum() == 0 and der(e) == pytest.approx(0.5), "HINT: 6 reference speaker frames, not 4."


def test_labels_are_free_but_consistent():
    ref = grid("xxxx....", "....xxxx")
    assert der(frame_errors(ref, grid("....xxxx", "xxxx...."))) == 0, "HINT: find the best mapping first."
    e = frame_errors(ref, grid("xx....xx", "..xxxx.."))
    assert e["confusion"].sum() == 4 and e["miss"].sum() == e["fa"].sum() == 0, "HINT: one mapping per chunk."


def test_different_slot_numbers():
    e = frame_errors(grid("xxx", "xxx", "xxx"), grid("xxx", "xxx"))
    assert e["miss"].sum() == 3 and e["confusion"].sum() == 0 and e["depth"].tolist() == [[3, 3, 3]]
    e = frame_errors(grid("xxx"), grid("x..", ".xx"))
    assert e["confusion"].sum() == 1, "HINT: one reference speaker can use only one slot."


def test_mapping_is_per_chunk_and_components_add_up():
    rng = np.random.default_rng(0)
    ref, hyp = rng.random((2, 20, 40, 3)) < 0.4
    e = frame_errors(ref, hyp)
    assert (e["fa"] - e["miss"] == hyp.sum(2) - ref.sum(2)).all()
    assert min(v.min() for v in e.values()) >= 0, "HINT: no component is ever negative."
    one = [frame_errors(ref[i:i + 1], hyp[i:i + 1])["confusion"].sum() for i in range(20)]
    assert e["confusion"].sum() == sum(one), "HINT: chunks do not share a mapping."
    deep = e["depth"] >= 2
    want = (e["miss"] + e["fa"] + e["confusion"])[deep].sum() / e["depth"][deep].sum()
    assert der(e, deep) == pytest.approx(want), "HINT: use the same frames above and below the line."


def test_floor():
    depth = np.array([[0, 1, 2, 3, 4], [3, 3, 0, 2, 1]])
    assert [miss_floor(depth, m) for m in (1, 2, 3, 4)] == [11, 5, 1, 0], "HINT: a 4-speaker frame costs 2 when m = 2."
    ref = np.random.default_rng(1).random((5, 50, 4)) < 0.6
    hyp = ref & (np.cumsum(ref, axis=2) <= 2)
    assert frame_errors(ref, hyp)["miss"].sum() == miss_floor(ref.sum(2), 2), "HINT: the best m = 2 answer reaches the floor."
