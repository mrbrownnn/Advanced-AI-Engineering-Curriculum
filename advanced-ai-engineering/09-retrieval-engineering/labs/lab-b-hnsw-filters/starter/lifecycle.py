"""Updates, deletes, replicas and result audits (Lesson 9.3). Fill the TODOs."""
from __future__ import annotations


class Replica:
    """One serving copy of the index. It applies a shared write log in order.

    An op is {"rev": int, "kind": "put" | "delete", "id": str, "vector": array (put only)}.
    Revisions start at 1 and have no gaps. The graph cannot remove a node, so a deleted or
    replaced node becomes a tombstone: the walk may pass through it, but it is never returned.
    """

    def __init__(self, make_graph):
        """make_graph() returns a new empty HNSWGraph."""
        self.make_graph = make_graph
        self.graph = make_graph()
        self.revision = 0       # last applied op
        # TODO: map article ids to graph nodes and back.

    def apply(self, op: dict) -> None:
        """Apply the next op. ValueError if op["rev"] is not revision + 1.

        put: insert the vector. If the id exists, the old vector must stop being returned.
        delete: make the id invisible. Deleting an unknown id changes only the revision.
        """
        raise NotImplementedError("HINT: a put on an existing id is a delete and an insert")

    @property
    def dead_fraction(self) -> float:
        """Tombstones / all graph nodes. 0.0 for an empty graph."""
        raise NotImplementedError("HINT: which nodes still belong to an article id?")

    def search(self, q, k, ef, allowed_ids=None) -> tuple[list[str], int]:
        """(article ids nearest first, distance evaluations). Filter inside the walk:
        no tombstones, and only allowed_ids when given."""
        raise NotImplementedError("HINT: one accept function can check both conditions")

    def rebuild(self) -> None:
        """Build a fresh graph from the live vectors only. The revision does not change."""
        raise NotImplementedError("HINT: old node numbers mean nothing in the new graph")


def audit_results(returned, live_now, allowed_now) -> dict:
    """Check served ids against the source of truth at this moment, not the replica's view.

    {"deleted": ids that no longer exist, "unauthorized": existing ids the caller may not
    see}. Keep the served order. Both lists empty means the answer was correct.
    """
    raise NotImplementedError("HINT: a stale replica believes its own state is current")


def converged(replicas, log_revision: int) -> bool:
    """True when every replica has applied the whole log."""
    raise NotImplementedError("HINT: an accepted write is not a visible write")
