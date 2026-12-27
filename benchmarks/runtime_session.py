"""Run one benchmark on an exclusive runtime using an injected provider."""

from pathlib import Path


class NoCapacity(Exception):
    """The provider has confirmed that no runtime was allocated."""


def run(transfer, coordination: Path, reviewed: str, *, pool):
    """Use a second GPU type only on a definitive capacity refusal.

    The provider must reconcile all session listings in vacant(), returning
    True only for confirmed vacancy. allocate() returns an owned runtime ID
    or raises. Other errors leave ownership uncertain and must propagate.
    """
    for gpu in ("L4", "G4"):
        if pool.vacant() is not True:
            raise RuntimeError("Runtime occupied or status uncertain")
        if coordination.read_text() != reviewed:
            raise RuntimeError("GPU coordination changed since review")
        try:
            rid = pool.allocate(gpu)
        except NoCapacity:
            continue
        if not isinstance(rid, str) or not rid.strip():
            raise RuntimeError("Allocation uncertain, reconcile before retrying")
        try:
            return transfer(rid)
        finally:
            pool.release(rid)
            if pool.vacant() is not True:
                raise RuntimeError("Verify release and ownership")
    raise NoCapacity("No L4 or G4 available")
