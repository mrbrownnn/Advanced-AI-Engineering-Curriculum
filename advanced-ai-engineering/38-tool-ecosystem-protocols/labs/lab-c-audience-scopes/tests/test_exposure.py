from exposure import all_tokens_exposure, current_token_exposure, scope_seconds


def g(n, at, ttl=3600):
    return {"scopes": list(range(n)), "issued_at": at, "expires_at": at + ttl}


def test_worked_numbers():
    assert scope_seconds([(4, 3600)]) == 14_400
    assert scope_seconds([(1, 1800), (2, 1800)]) == 5_400
    assert scope_seconds([(12, 3600)]) == 43_200
    assert scope_seconds([(2, 1800), (4, 1800)]) == 10_800


def test_current_token():
    assert current_token_exposure([g(1, 0), g(2, 1800)], 3600) == 5_400, "HINT: the newest token replaces the old."
    assert current_token_exposure([g(2, 0, ttl=100)], 3600) == 200, "HINT: an expired token grants nothing."


def test_all_tokens():
    assert all_tokens_exposure([g(1, 0), g(2, 1800)]) == 10_800, "HINT: nobody revoked the first token."
