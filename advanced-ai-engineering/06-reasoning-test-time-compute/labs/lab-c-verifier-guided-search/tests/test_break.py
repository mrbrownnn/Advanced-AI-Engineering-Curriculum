"""BREAK: starter/bugged_best_of_n.py answers every item and its scores look healthy.

Measure it first: work, scores, and accuracy on the same items under different conditions.
Then fix it in place. These tests pass once the fault is gone.
"""
from bugged_best_of_n import BestOfNService
from world import World


def _run(order, n=6, count=60):
    w = World(seed=11)
    items = w.items(count)
    return BestOfNService(w, n).run(items[::order]), w


def test_answers_do_not_depend_on_traffic_order():
    (fwd, _), (rev, _) = _run(1), _run(-1)
    changed = [i for i in fwd if fwd[i][0] != rev[i][0] or fwd[i][1] != rev[i][1]]
    assert not changed, (f"{len(changed)} of {len(fwd)} items changed when the same items arrived in another order. "
                         "HINT: items are independent. What does the service carry from one item to the next?")


def test_reported_score_is_the_score_of_the_returned_state():
    out, w = _run(1)
    wrong = [i for i, (state, score) in out.items() if abs(w.verify([state])[0] - score) > 1e-12]
    assert not wrong, (f"{len(wrong)} of {len(out)} reported scores differ from a fresh verifier call on the "
                       "returned state. HINT: reconcile executed verifier calls with the number you predict.")
