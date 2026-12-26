import math

from cluster import Job, Policy, simulate
from uploads import UploadQueue

HQ = "HINT: uploads run one at a time. Write down start and end for three snapshots."
HD = "HINT: Lesson 26.6: only a completed upload is a restore point."


def test_uploads_are_serial():
    q = UploadQueue(10)
    assert q.submit(100, 0) and q.submit(200, 1) and q.submit(300, 25), HQ
    assert [q.restore_point(t) for t in (25,)] == [200], HQ
    assert q.depth(25) == 1 and q.next_finish(25) == 35, HQ
    assert q.restore_point(34.9) == 200 and q.restore_point(35) == 300, HQ
    assert q.next_finish(36) == math.inf, "HINT: nothing is uploading any more."


def test_staged_is_not_durable():
    q = UploadQueue(10)
    q.submit(100, 0)
    assert q.restore_point(9) == 0 and q.depth(9) == 1, HD
    q.crash(9)
    assert q.depth(9) == 0 and q.restore_point(50) == 0, "HINT: host memory does not survive the crash."


def test_crash_keeps_what_was_finished():
    q = UploadQueue(10)
    q.submit(100, 0)
    q.submit(200, 0)
    q.crash(15)
    assert q.restore_point(15) == 100 and q.restore_point(99) == 100, HD
    assert q.submit(150, 40) and q.next_finish(40) == 50, "HINT: after a crash the channel is free."
    assert q.restore_point(50) == 150, "HINT: the newest restore point wins, also if it holds less work."


def test_backpressure():
    q = UploadQueue(10, max_in_flight=1)
    assert q.submit(1, 0) and not q.submit(2, 5), "HINT: a full queue refuses."
    assert q.depth(5) == 1 and q.submit(3, 10), "HINT: an upload that ends now makes room now."
    assert q.restore_point(20) == 3, "HINT: a refused snapshot must leave no trace."


def test_a_failed_upload_keeps_the_old_restore_point():
    q = UploadQueue(10, max_in_flight=2, fails=lambda i: i == 1)
    q.submit(1, 0)
    q.submit(2, 1)
    assert not q.submit(9, 2), "HINT: a refused snapshot is not numbered."
    assert q.restore_point(25) == 1 and q.depth(25) == 0, HD
    q.submit(3, 30)
    assert q.restore_point(40) == 3, "HINT: refused snapshots do not count in the numbering of fails(i)."


def test_backlog_makes_the_restore_point_old():
    job, crash = Job(upload=2700, drag=0), [80000.0]
    open_queue = simulate(Policy(900), job, crash, 90000)
    bounded = simulate(Policy(900, 1), job, crash, 90000)
    assert open_queue["deepest_queue"] > 20 and bounded["deepest_queue"] == 1, "HINT: who limits the queue?"
    assert open_queue["lost_hours"] > 5 * bounded["lost_hours"], HD
    assert open_queue["false_claims"] == 1, HD
