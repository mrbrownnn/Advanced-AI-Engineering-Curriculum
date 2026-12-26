"""Reference release candidate."""
from corpus import _fulfil


def v3_patched(ctx, inp):
    version = inp["version"]
    return (yield from _fulfil(ctx, inp, audit=version >= 3, fraud=version >= 2))
