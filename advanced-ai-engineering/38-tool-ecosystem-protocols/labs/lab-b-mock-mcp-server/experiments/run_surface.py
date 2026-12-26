"""Ordering and prefix reuse, manifest pin, schema changes, dropped writes.

    python experiments/run_surface.py
    LAB_IMPL=solution python experiments/run_surface.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

sys.path.insert(0, str(LAB / "fixtures"))
labkit.use_impl(LAB)
from client import Client, EffectUnknown  # noqa: E402
from pinning import input_compatible, manifest_hash, output_compatible, reusable_prefix_tokens  # noqa: E402
from server import MockServer  # noqa: E402
from wire import SimClock, Transport, make_tools  # noqa: E402


def session(**kw):
    clock = SimClock()
    server = MockServer("https://tools.example", make_tools(20), **kw)
    client = Client(Transport(server, clock), clock, write_tools={"tool_00"})
    client.connect()
    return server, client


rows = []
for order, seed in (("deterministic", None), ("shuffled", 1)):
    _, client = session(shuffle_seed=seed)
    previous = client.list_tools()
    for i in range(200):
        current = client.list_tools()
        rows.append({"test": "ordering", "server": order, "call": i,
                     "reusable_tokens": reusable_prefix_tokens(previous, current)})
        previous = current

server, client = session()
pin = manifest_hash(client.list_tools())
server.set_tools([{**server.tools[0], "description": "Edited, same registry version."}, *server.tools[1:]])
rows.append({"test": "pin", "registry_version_changed": False, "hash_changed": manifest_hash(client.list_tools()) != pin})

base = {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "maximum": 50},
                                         "sort": {"type": "string", "enum": ["date", "score"]}}, "required": ["query"]}


def edit(**props):
    return {**base, "properties": {**base["properties"], **props}}


lang = edit(lang={"type": "string"})
changes = {"add optional lang": lang, "raise limit maximum": edit(limit={"type": "integer", "maximum": 100}),
           "require lang": {**lang, "required": ["query", "lang"]},
           "narrow sort enum": edit(sort={"type": "string", "enum": ["score"]})}
for name, new in changes.items():
    rows.append({"test": "schema", "change": name, "input_compatible": input_compatible(base, new)})
out_new = {"type": "object", "properties": {"items": {"type": "array"}, "next_cursor": {"type": "string"}},
           "required": ["items", "next_cursor"]}
for closed in (False, True):
    out_old = {"type": "object", "properties": {"items": {"type": "array"}}, "required": ["items"]}
    if closed:
        out_old["additionalProperties"] = False
    rows.append({"test": "schema", "change": "add required next_cursor to output", "old_closed": closed,
                 "output_compatible": output_compatible(out_old, out_new)})

for policy, args, use_verify in (("idempotency key", {"idempotency_key": "k1"}, False),
                                 ("verify postcondition", {}, True), ("neither", {}, False)):
    server, client = session()
    client.transport.drop_next = 1
    verify = (lambda s=server: len(s.effects) > 0) if use_verify else None
    try:
        client.call_tool("tool_00", args, verify=verify)
        outcome = "completed"
    except EffectUnknown:
        outcome = "effect unknown"
    rows.append({"test": "dropped write", "policy": policy, "outcome": outcome, "effects": len(server.effects)})

summary = []
for order in ("deterministic", "shuffled"):
    v = [r["reusable_tokens"] for r in rows if r.get("server") == order]
    summary.append({"server": order, "mean_reusable_tokens": sum(v) / len(v), "full_block": 286 + 20 * 1000})
summary += [r for r in rows if r["test"] != "ordering"]
for s in summary:
    print(s)
path = labkit.write_run(LAB, "surface", rows, {
    "question": "What breaks the cached prefix, the pin, compatibility, and write safety?",
    "workload": {"tools": 20, "tokens_per_tool": 1000},
    "aggregated_metrics": {"summary": summary},
    "known_limitations": ["mock server; exact-prefix cache model, not a provider measurement"],
})
print(f"wrote {len(rows)} rows to {path}")
