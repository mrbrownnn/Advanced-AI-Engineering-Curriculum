import json
import pathlib
import sys

import pytest

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)


@pytest.fixture
def contract():
    return json.loads((LAB / "fixtures" / "contract.json").read_text())
