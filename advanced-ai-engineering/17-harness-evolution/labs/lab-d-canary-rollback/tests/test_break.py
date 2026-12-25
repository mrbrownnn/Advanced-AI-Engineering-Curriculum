import pytest

import bugged_rollback
from system import FakeSystem


@pytest.mark.parametrize("seed", [1, 2, 3, 17])
def test_on_call_rollback_leaves_no_unreadable_artifact(seed):
    s = FakeSystem(seed)
    bugged_rollback.run_rollback(s)
    s.run_to_end()
    assert s.unreadable() == [], \
        "HINT: compare the script's report with what the store holds later, and look at when."
