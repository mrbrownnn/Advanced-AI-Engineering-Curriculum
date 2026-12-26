# LAB B — Mock MCP Server: Versions, Caching, Subscriptions, Ordering

**Hardware**: CPU
**Effort**: 3h (2h implementation, 1h analysis)

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lessons 38.2 and 38.4).

## The situation

Your host talks to tool servers that change on their own schedule. Some speak the
2026-07-28 revision, some only the older handshake. You will build a small server
and client in one Python process, with no network and no SDK, and then measure what
goes stale, what breaks the cached prefix, and what happens to a write whose answer
is lost.

This is a **mock**. `fixtures/wire.py` says which message details come from the
lessons and which are choices made for this lab.

## PREDICT gate

Fill `report.md` §1-2 and commit before running anything in `experiments/`.

## What to build (`starter/`), in this order

1. `server.py`: eras, `server/discover`, the version error, list, call, subscriptions.
2. `cache.py`: the tool-list cache.
3. `client.py`: era detection, negotiation, subscription, and safe re-issue.
4. `pinning.py`: manifest hash, reusable prefix, name prefixing, staleness formula,
   schema compatibility.

Provided: simulated clock, in-memory transport (delay, loss, dropped responses),
change generators.

## What this package covers

All §06 variables are covered in simulation: protocol version (modern, legacy,
unknown), change rate, TTL, subscription on/off, ordering, authorization context,
schema changes, and the era cache. The pinned python-sdk server is not used.
Staleness numbers depend on the assumed change process, delay, and loss. They are
not measurements of any server. Change `TTL` in the script to sweep $T$.

With constant-rate changes and re-fetching every T seconds, the measured stale
fraction **must** match $p_{stale}$: that follows from the assumptions. The
informative arms are the ones that break an assumption.

## BREAK and falsify

1. Shuffle the order per request and measure the reusable prefix. A stable prefix
   under shuffling means your serializer sorts and the test is invalid.
2. Edit a description without changing the registry version. The hash must change.
3. Share a `private` list across two authorization contexts. The client must refuse.
4. Drop the stream of a write after commit. Any duplicate effect falsifies your
   retry policy.
5. **Planted bug**, after your own `cache.py` passes: `starter/bugged_cache.py`.
   It passes casual use. Measure it: copy it over a scratch copy of your `cache.py`,
   run `run_staleness.py`, and compare the lazy arm and fetches per read. Then
   restore your file. `tests/test_break.py` passes once the bug is fixed. (Opening
   the file earlier gives away much of `cache.py`.)

## Run

```bash
cd 38-tool-ecosystem-protocols/labs/lab-b-mock-mcp-server
python -m pytest tests -q
python experiments/run_staleness.py
python experiments/run_surface.py
```

Instructor: `LAB_IMPL=solution python -m pytest tests -q`.

## Submit

`report.md` (sections 1-2 committed first), your `starter/`, and the `results/`
directories you cite.
