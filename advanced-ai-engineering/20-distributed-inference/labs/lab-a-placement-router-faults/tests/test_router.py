from router import View, affinity, bounded_affinity, least_loaded


def views(*loads):
    return [View(i, x) for i, x in enumerate(loads)]


def test_least_loaded():
    assert least_loaded(7, views(5, 2, 9)) == 1
    assert least_loaded(7, [View(3, 1.0), View(1, 1.0)]) == 1, "HINT: ties go to the lowest id, not to list order."


def test_affinity_is_sticky_and_spreads():
    homes = {p: affinity(p, views(0, 0, 0, 0)) for p in range(400)}
    assert homes == {p: affinity(p, list(reversed(views(9, 1, 5, 0)))) for p in homes}, \
        "HINT: affinity must not depend on load or on the order of the list."
    counts = [list(homes.values()).count(i) for i in range(4)]
    assert min(counts) > 60, f"HINT: homes per replica {counts}. Use score()."


def test_only_prefixes_of_the_lost_replica_move():
    before = {p: affinity(p, views(0, 0, 0, 0)) for p in range(400)}
    after = {p: affinity(p, [v for v in views(0, 0, 0, 0) if v.id != 2]) for p in before}
    moved = [p for p in before if before[p] != after[p] and before[p] != 2]
    assert not moved, f"HINT: {len(moved)} prefixes moved although their home is still up. Their KV is wasted."


def test_bound_is_relative_to_the_mean():
    p, home = 5, affinity(5, views(0, 0, 0, 0))
    loads = [100.0] * 4
    loads[home] = 180.0                     # mean 120
    assert bounded_affinity(1.5, 0)(p, views(*loads)) == home, "HINT: 180 <= 1.5 * 120, so stay."
    loads[home] = 300.0                     # mean 150
    assert bounded_affinity(1.5, 0)(p, views(*loads)) != home, "HINT: 300 > 1.5 * 150, so spill."
    assert bounded_affinity(1.5, 75)(p, views(*loads)) == home, "HINT: slack is added to the limit."


def test_spill_goes_to_the_same_second_choice():
    policy, home = bounded_affinity(1.2, 0), affinity(5, views(0, 0, 0, 0))
    second = affinity(5, [v for v in views(0, 0, 0, 0) if v.id != home])
    for bump in range(4):
        loads = [10.0] * 4
        loads[bump] = 11.0                  # small differences must not change the choice
        loads[home] = 400.0
        assert policy(5, views(*loads)) == second, \
            "HINT: if a spill goes to the emptiest replica, the prefix ends up everywhere and hits nowhere."


def test_no_view_passes():
    assert bounded_affinity(0.5, 0)(5, views(10, 9, 10)) == 1, "HINT: fall back to least_loaded."
