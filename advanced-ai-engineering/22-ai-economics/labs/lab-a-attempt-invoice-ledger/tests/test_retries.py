import pytest
from retries import marginal_attempts_per_success, retry_economics

MIX = [(0.9, 0.95), (0.1, 0.20)]


def test_guided_practice_numbers():
    a1, s1 = retry_economics(MIX, 1)
    a3, s3 = retry_economics(MIX, 3)
    assert (a1, s1) == (pytest.approx(1.0), pytest.approx(0.875)), "HINT: cap 1 means no retry"
    assert (a3, s3) == (pytest.approx(1.19125), pytest.approx(0.948688, abs=1e-6)), \
        "HINT: mix classes by traffic share"
    assert marginal_attempts_per_success(MIX, 1, 3) == pytest.approx(2.595, abs=1e-3), \
        "HINT: extra attempts over extra successes"


def test_edge_probabilities():
    assert retry_economics([(1.0, 0.0)], 4) == (pytest.approx(4), pytest.approx(0)), "HINT: p = 0 spends the cap"
    assert marginal_attempts_per_success([(1.0, 1.0)], 1, 3) is None
