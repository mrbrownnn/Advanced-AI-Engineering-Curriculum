import copy

import pytest

from experts import add_copies, rank_loads, slowdown


def test_lesson_skew_numbers():
    hot = 0.30 * 32768
    loads = [hot] + [(32768 - hot) / 7] * 7
    assert slowdown(loads) == pytest.approx(2.4), "HINT: worst rank over the mean rank."
    with_copy = rank_loads(loads, [[e] for e in range(8)] + [[0]])
    assert with_copy[0] == with_copy[8] == pytest.approx(4915.2), "HINT: two copies share the load of one expert."
    assert sum(with_copy) == pytest.approx(32768), "HINT: a copy must not create assignments."


def test_rank_loads_general():
    assert rank_loads([6, 3, 0], [[0, 1], [0], [0]]) == pytest.approx([5, 2, 2])
    assert rank_loads([6, 3, 0], [[0], [1]]) == [6, 3], "HINT: an expert without load needs no copy."
    with pytest.raises(ValueError):
        rank_loads([6, 3, 1], [[0], [1]])


def test_add_copies_steps():
    load, place = [10, 10, 60, 10], [[0, 1], [2, 3], []]
    before = copy.deepcopy(place)
    assert add_copies(load, place, 1) == [[0, 1], [2, 3], [2]], "HINT: copy from the worst rank to an open rank."
    assert place == before, "HINT: return a new placement and leave the input alone."
    assert add_copies(load, place, 0) == before


def test_add_copies_stops_when_nothing_helps():
    assert add_copies([5, 5], [[0], [1]], 4) == [[0], [1]], "HINT: a copy that does not lower the worst load is wasted memory."


def test_the_best_expert_is_not_always_the_hottest():
    # Copying expert 0 (50) onto rank 1 gives max(25+30, 45+25) = 70. Copying expert 1 (30) gives 65.
    assert add_copies([50, 30, 45], [[0, 1], [2]], 1) == [[0, 1], [2, 1]], \
        "HINT: judge a move by the worst rank AFTER the move, on all ranks."


def test_one_extra_expert_per_rank():
    out = add_copies([40, 40, 1, 1], [[0, 1], [2], [3]], 8)
    assert all(len(r) - n <= 1 for r, n in zip(out, (2, 1, 1))), "HINT: each rank has memory for one extra expert."
    assert max(rank_loads([40, 40, 1, 1], out)) == pytest.approx(40)
