"""Your release candidate."""
from corpus import _fulfil  # noqa: F401  (you may use it or write the steps out)


def v3_patched(ctx, inp):
    """One function for every run. Runs started on version 1 or 2 keep exactly their
    old commands; runs with inp["version"] == 3 get the audit step and the fraud check.
    (Real runtimes use patch markers or version routing; here the version is in the
    Started input.)"""
    raise NotImplementedError("HINT: branch on something that is in the history")
