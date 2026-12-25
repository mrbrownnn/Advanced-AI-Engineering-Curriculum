import pytest

import tasks
from prompts import assemble, crossed, is_crossed
from toy_reader import line_tokens

FILL = tasks.filler(400, 0)
ITEM = tasks.make_item("sum", 6, 0)


def build(length=4000, pos=0.5, seed=1, item=ITEM):
    return assemble(FILL, list(item.evidence), list(item.distractors), length, pos, seed)


def test_crossed_has_every_cell_once():
    cells = crossed({"length": [1, 2, 3], "position": [0, 1], "task": ["x"]})
    assert len(cells) == 6 and len({tuple(sorted(c.items())) for c in cells}) == 6, "HINT: three lengths times two positions"


def test_is_crossed_detects_confounding():
    assert is_crossed([{"L": a, "P": b} for a in (1, 2) for b in (0, 1)], "L", "P")
    assert not is_crossed([{"L": 1, "P": 0}, {"L": 2, "P": 1}], "L", "P"), "HINT: here length and position move together"
    assert not is_crossed([{"L": 1, "P": 0}, {"L": 1, "P": 1}, {"L": 2, "P": 1}], "L", "P"), "HINT: one missing cell is enough"


@pytest.mark.parametrize("length", [600, 1000, 4000, 9000])
def test_length_is_controlled(length):
    n = sum(map(line_tokens, build(length)))
    assert length - max(map(line_tokens, FILL)) < n <= length, "HINT: evidence and distractors use part of the length budget too"


@pytest.mark.parametrize("pos", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_position_is_a_token_depth(pos):
    lines = build(pos=pos)
    at = lines.index(ITEM.evidence[0])
    assert lines[at:at + len(ITEM.evidence)] == list(ITEM.evidence), "HINT: keep the evidence together and in order"
    before = sum(map(line_tokens, lines[:at]))
    others = sum(map(line_tokens, lines)) - sum(map(line_tokens, ITEM.evidence))
    assert abs(before - pos * others) <= max(map(line_tokens, FILL)) / 2 + 1, "HINT: depth is measured in tokens, not in lines"
    if pos in (0.0, 1.0):
        assert before == pos * others, "HINT: the ends are exact"


def test_token_depth_differs_from_line_depth():
    fill = ["x."] * 50 + FILL[:200]
    lines = assemble(fill, ["alpha-1 quota is 5."], [], 3000, 0.5, 0)
    at = lines.index("alpha-1 quota is 5.")
    before, total = sum(map(line_tokens, lines[:at])), sum(map(line_tokens, lines))
    assert abs(before / total - 0.5) < 0.02, "HINT: short lines at the start: half the lines is not half the tokens"


def test_positions_are_paired():
    bg = [[x for x in build(pos=p) if x not in ITEM.evidence] for p in (0.0, 0.5, 1.0)]
    assert bg[0] == bg[1] == bg[2], "HINT: if the background changes with the position, you measure both at once"
    assert set(ITEM.distractors) <= set(bg[0]), "HINT: every distractor must be present"
    assert build(seed=1) == build(seed=1) and build(seed=1) != build(seed=2), "HINT: only the seed chooses the distractor places"


def test_filler_is_a_prefix():
    used = [x for x in build() if x in set(FILL)]
    assert used == FILL[:len(used)], "HINT: use the filler in order, so that longer prompts extend shorter ones"


def test_impossible_prompts_are_refused():
    with pytest.raises(ValueError):
        build(length=20)
    with pytest.raises(ValueError):
        assemble(FILL[:3], list(ITEM.evidence), [], 4000, 0.5, 0)
