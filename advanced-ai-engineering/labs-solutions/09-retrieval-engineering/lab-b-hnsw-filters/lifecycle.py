"""Reference: a replica that applies a write log, with tombstones and rebuild."""
from __future__ import annotations

from hnsw_search import search


class Replica:
    def __init__(self, make_graph):
        self.make_graph = make_graph
        self.graph = make_graph()
        self.revision = 0
        self.node_of: dict[str, int] = {}
        self.id_of: dict[int, str] = {}

    def apply(self, op: dict) -> None:
        if op["rev"] != self.revision + 1:
            raise ValueError(f"replica at revision {self.revision} cannot apply {op['rev']}")
        old = self.node_of.pop(op["id"], None)
        if old is not None:
            del self.id_of[old]
        if op["kind"] == "put":
            node = self.graph.insert(op["vector"])
            self.node_of[op["id"]], self.id_of[node] = node, op["id"]
        self.revision = op["rev"]

    @property
    def dead_fraction(self) -> float:
        return 1 - len(self.id_of) / len(self.graph) if len(self.graph) else 0.0

    def search(self, q, k, ef, allowed_ids=None):
        def accept(n):
            i = self.id_of.get(n)
            return i is not None and (allowed_ids is None or i in allowed_ids)
        r = search(self.graph, q, k, ef, accept=accept)
        return [self.id_of[n] for _, n in r.hits], r.visited

    def rebuild(self) -> None:
        old, live = self.graph, sorted(self.id_of.items())
        self.graph = self.make_graph()
        self.node_of, self.id_of = {}, {}
        for node, i in live:
            new = self.graph.insert(old.vectors[node])
            self.node_of[i], self.id_of[new] = new, i


def audit_results(returned, live_now, allowed_now) -> dict:
    return {"deleted": [i for i in returned if i not in live_now],
            "unauthorized": [i for i in returned if i in live_now and i not in allowed_now]}


def converged(replicas, log_revision: int) -> bool:
    return all(r.revision == log_revision for r in replicas)
