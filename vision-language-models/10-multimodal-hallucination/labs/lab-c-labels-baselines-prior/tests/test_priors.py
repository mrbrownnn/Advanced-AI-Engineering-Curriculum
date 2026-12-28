import copy
import math

import pytest

from priors import (constant_baselines, fingerprint, image_gain, override_rate, prior_agreement, ranks, recall_ceiling,
                    relabel, retained_above)


def rows(n_yes, n_no):
    return [{"question_id": i, "image_id": i // 6, "object": f"o{i}", "label": "yes" if i < n_yes else "no"}
            for i in range(n_yes + n_no)]


def test_fingerprint_identifies_the_questions():
    r = rows(1500, 1410)
    f = fingerprint(r)
    assert (f["rows"], f["yes"], f["no"]) == (2910, 1500, 1410), "HINT: count before you compare."
    renumbered = [{**x, "question_id": 9999 - i, "note": "x"} for i, x in enumerate(reversed(r))]
    assert fingerprint(renumbered)["sha256"] == f["sha256"], "HINT: order, numbering and extra fields are not the question."
    for changed in ([{**r[0], "label": "no"}] + r[1:], [{**r[0], "object": "cat"}] + r[1:],
                    [{**r[0], "image_id": 77}] + r[1:], r + r[:1], r[1:]):
        assert fingerprint(changed)["sha256"] != f["sha256"], "HINT: image, object, label and multiplicity all matter."


@pytest.mark.parametrize("yes,no,best", [(1500, 1410, .515), (1159, 1615, .582), (1193, 1534, .563), (1187, 1497, .558), (5, 5, .5)])
def test_constant_baselines(yes, no, best):
    b = constant_baselines(r["label"] for r in rows(yes, no))
    assert round(b["best"], 3) == best, "HINT: Lesson 10.4: the majority answer, whichever it is."
    assert math.isclose(b["always_yes"], yes / (yes + no)) and math.isclose(b["always_yes"] + b["always_no"], 1) \
        and b["yes_share"] == b["always_yes"], "HINT: the two constant answers sum to 1."


def test_relabel_and_ceiling():
    r = rows(10, 10)
    fix = {(x["image_id"], x["object"]): v for x, v in zip(r, ["no", "ambiguous", "yes"])}
    fix[(r[15]["image_id"], r[15]["object"])] = "yes"
    before = copy.deepcopy(r)
    new = relabel(r, fix)
    assert r == before, "HINT: the original file must stay usable for the second score."
    assert len(new) == 19 and [x["question_id"] for x in new[:3]] == [0, 2, 3], "HINT: ambiguous rows leave; numbers stay."
    assert sum(x["label"] == "yes" for x in new) == 9, "HINT: corrections go both ways, and no entry means no change."
    assert math.isclose(recall_ceiling(r, fix), 8 / 9), "HINT: only questions labelled yes in the ORIGINAL file, without the ambiguous one."


def test_gain_and_retention():
    g, rho = image_gain(.86, .62)
    assert math.isclose(g, .24) and round(rho, 3) == .721, "HINT: guided practice (a) of Lesson 10.5."
    assert math.isclose(retained_above(.8, .6, .5), 1 / 3), "HINT: 0.10 of 0.30 is left."
    assert retained_above(.8, .45, .5) < 0 and retained_above(.5, .4, .5) is None, "HINT: below the constant answer nothing is retained."


def test_override_rate():
    truth, pred, blind = ["blue"] * 200, ["blue"] * 130 + ["yellow"] * 56 + ["red"] * 14, ["yellow"] * 200
    assert math.isclose(override_rate(pred, truth, blind), .8), "HINT: 56 of 70 wrong answers, not of 200 items."
    assert override_rate(truth, truth, blind) is None, "HINT: no error, no rate."


def test_prior_agreement_has_a_base_rate():
    labels = ["no"] * 8 + ["yes"] * 8
    preds = ["yes"] * 4 + ["no"] * 4 + ["no"] * 2 + ["yes"] * 6
    blind = ["yes", "no", "no", "no", "yes", "no", "no", "yes"] + ["no", "yes"] + ["no"] * 5 + ["yes"]
    a = prior_agreement(preds, labels, blind)
    assert (a["FP"], a["FP_base"], a["FN"], a["FN_base"]) == (.25, .375, .5, .75), \
        "HINT: FP agree with a blind 'yes', FN with a blind 'no'. The base covers right and wrong answers of that label."
    assert prior_agreement(["yes"], ["yes"], ["no"])["FP"] is None, "HINT: no such rows, no share."


def test_ranks():
    assert ranks({"a": .8, "b": .9, "c": .8, "d": .1}) == {"b": 1, "a": 2, "c": 2, "d": 4}, "HINT: ties share the better rank."
