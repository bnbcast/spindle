"""Near-duplicate detection with bottom-k sketches.

Bottom-k MinHash (KMV): keep the k smallest 64-bit shingle hashes per document.
Candidate pairs come from banded LSH over the sorted sketch; pairs are confirmed
with a KMV Jaccard estimate. Exact duplicates are already collapsed by sha256.

This is dependency-free and fine for 10k-100k documents. For millions, swap the
sketch backend for `datasketch` or a Spark job; the record shapes stay the same.
"""

from __future__ import annotations

import heapq
from itertools import combinations

from .util import stable_hash, word_shingles

SKETCH_K = 64
BANDS = 8
ROWS = SKETCH_K // BANDS
JACCARD_THRESHOLD = 0.8


def bottom_k(text: str, k: int = SKETCH_K) -> tuple[int, ...]:
    shingles = word_shingles(text)
    if not shingles:
        return ()
    smallest = heapq.nsmallest(k, (stable_hash(shingle) for shingle in shingles))
    return tuple(sorted(smallest))


def jaccard_estimate(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or not b:
        return 0.0
    set_a, set_b = set(a), set(b)
    k = min(len(set_a), len(set_b))
    union = sorted(set_a | set_b)
    if len(union) <= k:
        return len(set_a & set_b) / len(union)
    threshold = union[k - 1]
    window = {h for h in union if h <= threshold}
    return len(set_a & set_b & window) / len(window)


class _UnionFind:
    def __init__(self, items):
        self._parent = {item: item for item in items}

    def find(self, item):
        parent = self._parent
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[root_b] = root_a


def cluster_docs(docs: list[dict], threshold: float = JACCARD_THRESHOLD) -> dict[str, str]:
    """docs: [{"sha256": ..., "text": ...}] -> sha256 -> cluster representative."""
    sketches = {doc["sha256"]: bottom_k(doc["text"]) for doc in docs}
    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = {}
    for sha, sketch in sketches.items():
        if len(sketch) < SKETCH_K:
            continue
        for band in range(BANDS):
            key = (band, sketch[band * ROWS : (band + 1) * ROWS])
            buckets.setdefault(key, []).append(sha)

    union_find = _UnionFind(sketches)
    for members in buckets.values():
        if len(members) < 2:
            continue
        for left, right in combinations(members, 2):
            if union_find.find(left) == union_find.find(right):
                continue
            if jaccard_estimate(sketches[left], sketches[right]) >= threshold:
                union_find.union(left, right)
    return {sha: union_find.find(sha) for sha in sketches}


def plan_duplicates(docs: list[dict]) -> list[dict]:
    """Return [{sha256, cluster, keep}] - longest text wins, sha breaks ties."""
    clusters = cluster_docs(docs)
    by_cluster: dict[str, list[dict]] = {}
    for doc in docs:
        by_cluster.setdefault(clusters[doc["sha256"]], []).append(doc)

    rows = []
    for members in by_cluster.values():
        representative = sorted(members, key=lambda d: (-len(d["text"]), d["sha256"]))[0]
        for doc in members:
            rows.append(
                {
                    "sha256": doc["sha256"],
                    "cluster": representative["sha256"],
                    "keep": doc["sha256"] == representative["sha256"],
                }
            )
    return sorted(rows, key=lambda row: row["sha256"])
