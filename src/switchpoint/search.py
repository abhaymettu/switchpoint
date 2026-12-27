"""Finite intervention trials with exact checks for small returned masks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Trial:
    promoted: tuple[str, ...]
    passes: tuple[bool, ...]


def shrink(mask, check, exact_limit=4):
    """Reduce a passing mask, rechecking deletions after every success.

    Solvers use at most four sites. A direct higher limit opts in to a
    bounded proof of at most 64 subsets (six sites). "inclusion-minimal"
    proves no proper subset works, not minimum cardinality across masks.
    """
    mask = tuple(mask)
    size = len(mask) // 2
    while size:
        for i in range(0, len(mask), size):
            smaller = mask[:i] + mask[i + size :]
            if check(smaller):
                mask = smaller
                break
        else:
            size //= 2
        size = min(size, len(mask) // 2)
    if len(mask) == 1 and check(()):
        mask = ()
    if len(mask) <= min(6, exact_limit):
        for k in range(len(mask) - 1):  # single deletions checked at the fixed point
            for subset in combinations(mask, k):
                if check(subset):
                    return subset, "inclusion-minimal"
        return mask, "inclusion-minimal"
    return mask, "one-deletion-minimal"


def bisect_ends(sites, check):
    """Check both directions of contiguous bisection. A failed length need not rule out shorter ones."""
    best = sites
    for suffix in (True, False):
        lo, hi = 0, len(sites)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            trial = sites[-mid:] if suffix else sites[:mid]
            if check(trial):
                hi = mid
                if len(trial) < len(best):
                    best = trial
            else:
                lo = mid
    return best


def ddmin(sites, check):
    """Classic adaptive-granularity subset and complement tests."""
    n = 2
    while len(sites) > 1:
        blocks = [(i * len(sites) // n, (i + 1) * len(sites) // n) for i in range(n)]
        for a, b in blocks:
            if check(sites[a:b]):
                sites = sites[a:b]
                n = 2
                break
        else:
            for a, b in blocks:
                if check(sites[:a] + sites[b:]):
                    sites = sites[:a] + sites[b:]
                    n = max(2, n - 1)
                    break
            else:
                if n == len(sites):
                    break
                n = min(2 * n, len(sites))
    return sites


def targeted(ranked, check, exact_limit=4):
    """Grow a ranked prefix geometrically, then reduce a checked success.

    A failed prefix never prunes the next trial. Shrink can drop arbitrary
    sites, including the first, even when success is nonmonotone.
    """
    size = 1
    while size < len(ranked):
        candidate = ranked[:size]
        if check(candidate):
            return shrink(candidate, check, exact_limit)
        size *= 2
    if not check(ranked):
        raise RuntimeError("Promoting all decision ancestors failed")
    return shrink(ranked, check, exact_limit)


def search(graph, method, check, ranked, exact_limit):
    """Compare the prescribed rivals. Never infer success for an untested subset."""
    # Problem.solve historically passes ten even when no limit was requested.
    exact_limit = min(4, exact_limit)
    if check(()):
        return (), "inclusion-minimal"
    sites = tuple(n for n in graph.names if n in graph.ancestors)
    if method == "polygraphy_prefix_suffix":
        return bisect_ends(sites, check), "contiguous-bisection"
    if method == "ddmin_search":
        return ddmin(sites, check), "one-deletion-minimal"
    endpoint = graph.endpoint
    if endpoint and check((endpoint,)):
        return (endpoint,), "inclusion-minimal"
    if method == "polygraphy_search":
        # Strong hybrid rival. Layerwise singleton scan, then bisect the length
        # of a high-precision suffix. Only a checked success can replace the incumbent.
        for name in reversed(sites):
            if check((name,)):
                return (name,), "inclusion-minimal"
        incumbent = sites
        if not check(incumbent):
            raise RuntimeError("Promoting all decision ancestors failed")
        lo, hi = 1, len(sites)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if check(sites[-mid:]):
                hi, incumbent = mid, sites[-mid:]
            else:
                lo = mid
        return shrink(incumbent, check, exact_limit)
    return targeted(ranked, check, exact_limit)
