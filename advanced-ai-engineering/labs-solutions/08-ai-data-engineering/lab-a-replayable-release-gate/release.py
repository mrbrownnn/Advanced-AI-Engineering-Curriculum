"""Reference: immutable snapshots, replayable releases, lineage and deletion (Lesson 8.1)."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass


class IntegrityError(Exception):
    """Stored bytes no longer match the digest that names them."""


class ReplayError(Exception):
    """A declared input is missing or unusable, so the release cannot be rebuilt."""


NORMALIZERS = {
    "norm-v1": lambda s: " ".join(s.lower().split()),
    "norm-v2": lambda s: " ".join("".join(c for c in s.lower() if c.isalnum() or c.isspace()).split()),
}


def content_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class SnapshotStore:
    def __init__(self):
        self._blobs: dict[str, bytes] = {}

    def put(self, rows: list[dict]) -> str:
        blob = canonical_bytes(rows)
        digest = hashlib.sha256(blob).hexdigest()
        self._blobs.setdefault(digest, blob)
        return digest

    def get(self, digest: str) -> list[dict]:
        blob = self._blobs[digest]
        if hashlib.sha256(blob).hexdigest() != digest:
            raise IntegrityError(digest)
        return json.loads(blob)


@dataclass(frozen=True)
class Release:
    rows: tuple        # released rows, sorted by id
    ledger: dict       # id -> {"status", "canonical", "parents", "raw", "normalized", "version"}
    manifest: dict

    def ids(self) -> set[str]:
        return {r["id"] for r in self.rows}


def descendants(parents: dict[str, list[str]], roots) -> set[str]:
    children: dict[str, list[str]] = {}
    for rid, ps in parents.items():
        for p in ps:
            children.setdefault(p, []).append(rid)
    seen, stack = set(roots), list(roots)
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def build_release(store: SnapshotStore, sources: dict[str, str], normalizer: str = "norm-v1",
                  deleted=()) -> Release:
    rows = [r for digest in sources.values() for r in store.get(digest)]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record id across sources")
    rows.sort(key=lambda r: r["id"])
    parents = {r["id"]: list(r.get("parents", [])) for r in rows}
    gone = descendants(parents, deleted)
    norm = NORMALIZERS[normalizer]
    ledger, first, kept = {}, {}, []
    for r in rows:
        rid, key = r["id"], content_id(norm(r["text"]))
        entry = {"status": "kept", "canonical": rid, "parents": parents[rid], "version": r["version"],
                 "raw": content_id(r["text"]), "normalized": key}
        if rid in gone:
            entry.update(status="deleted", canonical=None)
        elif key in first:
            entry.update(status="duplicate", canonical=first[key])
        else:
            first[key] = rid
            kept.append(r)
        ledger[rid] = entry
    manifest = {"sources": dict(sorted(sources.items())), "normalizer": normalizer,
                "deleted": sorted(deleted), "count": len(kept),
                "output_sha256": hashlib.sha256(canonical_bytes(kept)).hexdigest()}
    return Release(tuple(kept), ledger, manifest)


def replay(store: SnapshotStore, manifest: dict) -> Release:
    try:
        out = build_release(store, manifest["sources"], manifest["normalizer"], manifest["deleted"])
    except (KeyError, IntegrityError) as e:
        raise ReplayError(f"declared input unavailable: {e}") from e
    if out.manifest != manifest:
        raise ReplayError("rebuilt release differs from its manifest")
    return out


def delete(store: SnapshotStore, manifest: dict, ids) -> Release:
    m = copy.deepcopy(manifest)
    return build_release(store, m["sources"], m["normalizer"], sorted(set(m["deleted"]) | set(ids)))


def surviving_descendants(release_ids, parents: dict[str, list[str]], deleted) -> set[str]:
    deleted, bad = set(deleted), set()
    for rid in release_ids:
        todo, seen = [rid], set()
        while todo:
            x = todo.pop()
            if x in deleted:
                bad.add(rid)
                break
            if x not in seen:
                seen.add(x)
                todo += parents.get(x, [])
    return bad
