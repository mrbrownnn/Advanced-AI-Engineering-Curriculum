"""Restore drill on real files, and BREAK: starter/bugged_store.py."""
import json

import numpy as np
import pytest

from bugged_store import save
from disk import Disk, Killed
from restore import newest_restorable

HR = "HINT: a checkpoint counts only if its manifest is readable and every file matches it."
HB = ("HINT: Flip one byte on the way to the disk, and follow it: what is in memory, what is in the "
      "file, and what is in the manifest?")


def state(step):
    rng = np.random.default_rng(step)
    return {"weights": rng.normal(size=(8, 4)), "moment": rng.normal(size=(8, 4)), "step": np.array([float(step)])}


def check(disk, step):
    got = newest_restorable(disk)
    assert got is not None and got[0] == step, f"restored {got and got[0]}, wanted {step}. {HR}"
    for name, want in state(step).items():
        assert np.array_equal(got[1][name], want), f"{name} differs from what was saved. {HB}"


def test_round_trip_and_newest(tmp_path):
    disk = Disk(tmp_path)
    assert newest_restorable(disk) is None, "HINT: an empty disk has no checkpoint."
    for s in (20, 100, 30):
        save(disk, s, state(s))
    check(disk, 100)


@pytest.mark.parametrize("write", range(4))
def test_killed_during_each_write(tmp_path, write):
    disk = Disk(tmp_path)
    save(disk, 10, state(10))
    disk.kill_at = write
    with pytest.raises(Killed):
        save(disk, 20, state(20))
    check(disk, 10)


def test_damage_after_the_save(tmp_path):
    disk = Disk(tmp_path)
    for s in (10, 20, 30, 40):
        save(disk, s, state(s))
    (tmp_path / "step-00000040/moment.bin").unlink()
    data = bytearray((tmp_path / "step-00000030/weights.bin").read_bytes())
    data[40] ^= 1
    (tmp_path / "step-00000030/weights.bin").write_bytes(data)
    check(disk, 20)
    (tmp_path / "step-00000020/manifest.json").write_text(json.dumps({"step": 20}))
    check(disk, 10)


def test_nothing_left(tmp_path):
    disk = Disk(tmp_path)
    save(disk, 10, state(10))
    (tmp_path / "step-00000010/weights.bin").write_bytes(b"")
    assert newest_restorable(disk) is None, HR


@pytest.mark.parametrize("write", range(3))
def test_a_flipped_byte_during_the_save(tmp_path, write):
    disk = Disk(tmp_path)
    save(disk, 10, state(10))
    disk.flip_at = write
    save(disk, 20, state(20))
    check(disk, 10)
