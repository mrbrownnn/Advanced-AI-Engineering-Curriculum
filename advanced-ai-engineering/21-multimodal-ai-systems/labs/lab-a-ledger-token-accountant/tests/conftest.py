import json
import pathlib
import sys

import pytest

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)


@pytest.fixture(scope="session")
def configs():
    return json.loads((LAB / "fixtures" / "processor_configs.json").read_text())


@pytest.fixture(scope="session")
def inputs():
    return json.loads((LAB / "fixtures" / "inputs.json").read_text())
