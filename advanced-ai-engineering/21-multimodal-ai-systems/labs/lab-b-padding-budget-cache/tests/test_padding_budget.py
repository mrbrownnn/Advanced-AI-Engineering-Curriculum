import pytest

from encoder_budget import schedule_encoder
from padding import padded_slots, padding_efficiency, pooled_efficiency


def test_lesson_padding_examples():
    assert padded_slots([576, 1948, 1222]) == 5844, "HINT: every item pads to the longest."
    assert padding_efficiency([576, 1948, 1222]) == pytest.approx(3746 / 5844), "HINT: worked example 1."
    assert padding_efficiency([5, 4, 3]) == pytest.approx(0.8), "HINT: worked example 2."
    assert padding_efficiency([250]) == 1.0 and padding_efficiency([]) == 1.0, "HINT: edge cases."
    assert padding_efficiency([0, 0]) == 1.0, "HINT: nothing allocated, nothing wasted."


def test_pooled_is_not_a_mean_of_ratios():
    assert pooled_efficiency([[10, 1000], [10, 10]]) == pytest.approx(1030 / 2020), \
        "HINT: a large batch must count more than a small one."


def item(i, offset, embeds):
    return {"id": i, "offset": offset, "embeds": embeds}


def test_budget_worked_example():
    items = [item("a", 10, 1948), item("b", 1970, 1222)]
    out = schedule_encoder(items, (0, 4000), 2048, set(), 10_000)
    assert out == {"encode": ["a"], "token_end": 1970}, "HINT: Lesson 21.3, worked example 4."


def test_budget_boundaries():
    items = [item("a", 10, 100), item("b", 200, 100)]
    assert schedule_encoder(items, (0, 500), 200, set(), 200)["encode"] == ["a", "b"], \
        "HINT: exactly filling the budget fits."
    assert schedule_encoder(items, (0, 500), 199, set(), 1000) == {"encode": ["a"], "token_end": 200}, \
        "HINT: one over does not."
    assert schedule_encoder(items, (0, 500), 1000, set(), 150) == {"encode": ["a"], "token_end": 200}, \
        "HINT: the encoder cache must be able to hold the outputs too."


def test_later_small_item_cannot_jump_the_queue():
    items = [item("a", 0, 100), item("big", 100, 500), item("small", 700, 10)]
    out = schedule_encoder(items, (0, 900), 200, set(), 1000)
    assert out == {"encode": ["a"], "token_end": 100}, "HINT: the longest PREFIX of items."


def test_cached_items_are_free():
    items = [item("a", 0, 1000), item("b", 1000, 150)]
    out = schedule_encoder(items, (0, 2000), 200, {"a"}, 200)
    assert out == {"encode": ["b"], "token_end": 2000}, "HINT: a hit skips encoding and budget."


def test_window_overlap():
    items = [item("done", 0, 50), item("part", 80, 40), item("later", 500, 10)]
    out = schedule_encoder(items, (100, 500), 1000, set(), 1000)
    assert out == {"encode": ["part"], "token_end": 500}, "HINT: half-open intervals; partial overlap counts."
    out = schedule_encoder([item("x", 80, 40)], (100, 500), 10, set(), 1000)
    assert out["token_end"] == 100, "HINT: the decoder cannot move backwards."
