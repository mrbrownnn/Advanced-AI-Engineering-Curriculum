"""Hand-written traces for Lab A (synthetic).

F16_ORIGINAL is the 8-step failing trace printed in Lesson 16.2.
PRACTICE is the trace of Lesson 16.2 Guided Practice (a).
"""
from payments import note, open_account, read, transfer

F16_ORIGINAL = (
    open_account("B"), read("A"), note("y"), read("A"), note("x"),
    transfer("i1", "B", 59, ("ack_lost", "ack_lost")),
    transfer("i2", "B", 29, ("req_lost", "req_lost")),
    transfer("i3", "B", 54, ("none", "req_lost")),
)

PRACTICE = (
    open_account("B"), read("A"),
    transfer("i1", "B", 40, ("req_lost", "ack_lost")),
    transfer("i2", "B", 7, ("ack_lost", "none")),
)
