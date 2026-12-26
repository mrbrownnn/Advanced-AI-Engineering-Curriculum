"""The five-child fixture of README Lesson 14.4. Synthetic. Times in seconds."""
CHILDREN = ["c1", "c2", "c3", "c4", "c5"]
DEADLINE = 10.0

# completion messages in arrival order: (child, attempt, kind, time)
MESSAGES = [
    ("c1", 1, "completed", 2.0),
    ("c2", 1, "completed", 3.0),
    ("c2", 1, "completed", 3.5),   # the same completion delivered again
    ("c3", 1, "completed", 4.0),
    ("c5", 1, "failed", 5.0),
    ("c5", 2, "completed", 8.0),
    ("c4", 1, "completed", 12.0),
]

# (child, start, natural end) of every attempt, if nothing cancels it
ATTEMPTS = [("c1", 0, 2), ("c2", 0, 3), ("c3", 0, 4), ("c4", 0, 12), ("c5", 0, 5), ("c5", 5, 8)]
