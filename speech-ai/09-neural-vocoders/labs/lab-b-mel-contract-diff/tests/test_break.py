"""BREAK: starter/bugged_extractor.py runs, returns the right shapes, and is wrong for some callers.

Needs your melspec.py. Find the cause by measuring, and fix it in place.
"""
from dataclasses import replace

import numpy as np

from bugged_extractor import MelExtractor
from contract import BIGVGAN_V2, HIFIGAN_V1, VOCOS
from melspec import log_mel

X = np.random.default_rng(1).standard_normal(8000) * 0.1
TENANTS = [HIFIGAN_V1, BIGVGAN_V2, VOCOS, replace(HIFIGAN_V1, scale="htk"),
           replace(HIFIGAN_V1, scale="htk", norm=None), replace(VOCOS, scale="slaney"),
           replace(HIFIGAN_V1, power=2.0), HIFIGAN_V1]
HINT = "HINT: does the answer for one contract depend on which contract was asked for before it?"


def test_every_tenant_gets_its_own_contract():
    for order in (TENANTS, TENANTS[::-1]):
        extract = MelExtractor()
        for i, c in enumerate(order):
            worst = np.abs(extract(X, c) - log_mel(X, c)).max()
            assert worst < 1e-9, f"call {i} is off by up to {worst:.2f} nats. {HINT}"


def test_matrices_are_still_reused():
    extract = MelExtractor()
    for _ in range(3):
        extract(X, HIFIGAN_V1), extract(X, BIGVGAN_V2)
    assert extract.builds == 2, "HINT: the repair must not rebuild the matrix on every call."
