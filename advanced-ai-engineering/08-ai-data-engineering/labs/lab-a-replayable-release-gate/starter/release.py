"""Immutable snapshots, replayable releases, lineage and deletion (Lesson 8.1).

A source row is a dict: {"id", "version", "text"}. A synthetic row also has
"parents" (list of ids) and "generator" (revision string). A release is a pure
function of the inputs named in its manifest. Nothing else may influence it.
"""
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
    """First 12 hex digits of SHA-256 over the UTF-8 bytes of text. No normalization here."""
    raise NotImplementedError("HINT: Lesson 8.1 gives the exact definition; hash bytes, not a Python object")


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class SnapshotStore:
    def __init__(self):
        self._blobs: dict[str, bytes] = {}

    def put(self, rows: list[dict]) -> str:
        """Store rows and return the full SHA-256 hex digest of canonical_bytes(rows).

        Later changes to the caller's list must not reach the store. Putting the same
        rows twice returns the same digest.
        """
        raise NotImplementedError("HINT: store bytes under the name computed from those bytes")

    def get(self, digest: str) -> list[dict]:
        """Return a fresh copy of the rows named by digest.

        KeyError if the digest is unknown. IntegrityError if the stored bytes (in
        self._blobs) no longer hash to the digest.
        """
        raise NotImplementedError("HINT: a name that is a hash lets you check the content on every read")


@dataclass(frozen=True)
class Release:
    rows: tuple        # released rows, sorted by id
    ledger: dict       # id -> {"status", "canonical", "parents", "raw", "normalized", "version"}
    manifest: dict

    def ids(self) -> set[str]:
        return {r["id"] for r in self.rows}


def descendants(parents: dict[str, list[str]], roots) -> set[str]:
    """roots plus every record derived from them, directly or through other records.

    parents maps id -> ids it was derived from. Records may come in any order, a
    record may have several parents, and a root may be absent from parents.
    """
    raise NotImplementedError("HINT: derivation is a graph; how far can one source reach?")


def build_release(store: SnapshotStore, sources: dict[str, str], normalizer: str = "norm-v1",
                  deleted=()) -> Release:
    """Build a release from snapshots. sources maps a source name to a snapshot digest.

    - Rows are processed and released in ascending string order of id. Neither the
      order of `sources` nor the row order inside a snapshot changes the output.
    - The same id twice across all sources: ValueError.
    - `deleted` ids and all their descendants leave the release: status "deleted",
      canonical None.
    - Among the remaining rows, dedup keeps the lowest id per content_id of the
      normalized text. Others get status "duplicate" and canonical = the kept id.
    - Kept rows have status "kept" and canonical = their own id.
    - ledger has one entry per input row: status, canonical, parents, version,
      raw (content_id of text), normalized (content_id of normalized text).
    - manifest has: sources (name -> digest), normalizer, deleted (sorted list of the
      requested ids), count, output_sha256 (over canonical_bytes of the released
      row list).
    """
    raise NotImplementedError("HINT: apply deletion before dedup, then ask who is the lowest eligible id in each cluster")


def replay(store: SnapshotStore, manifest: dict) -> Release:
    """Rebuild a release from its manifest alone.

    ReplayError if a snapshot is missing or corrupt, or if the rebuilt manifest
    (count and output hash included) is not equal to the given one.
    """
    raise NotImplementedError("HINT: a replay that is not compared with the original proves nothing")


def delete(store: SnapshotStore, manifest: dict, ids) -> Release:
    """Return a new release with ids deleted in addition to all earlier deletions.

    The old manifest must not change. Dedup must run again.
    """
    raise NotImplementedError("HINT: was some record removed only because it duplicated a record that is now gone?")


def surviving_descendants(release_ids, parents: dict[str, list[str]], deleted) -> set[str]:
    """Audit: the members of release_ids that are in `deleted` or have an ancestor in it.

    Write it without calling descendants(). An audit that shares code with the
    thing it audits shares its bugs. An empty set means deletion has converged.
    """
    raise NotImplementedError("HINT: start from each survivor and walk up, not from the deleted ids down")
