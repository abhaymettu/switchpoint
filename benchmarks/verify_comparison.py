"""Read-only verification of frozen CPU decisions. Never fits or invokes the solver."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch


def check(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for key in expected:
            check(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check(a, b)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10), (
            actual,
            expected,
        )
    else:
        assert actual == expected, (actual, expected)


def hash_row(row):
    h = hashlib.sha256()
    for x in row:
        h.update(str((x.dtype, x.shape)).encode())
        h.update(bytes(x.reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()


def cost(name, y, context):
    if name == "braking":
        speed, limit = context
        return max(0.0, 2.0 * speed - y - limit)
    if name in ("blind", "retrieval"):
        return float(y != context[0])
    return float(sum(a != b for a, b in zip(y, context[0], strict=True)))


def flops(name, record):
    n = len(record["ids"])
    state = record["state"]
    if name == "radio":
        return {"head": n * 8 * 2 * 32 * 32}
    if name == "braking":
        return {"transition": n * 17 * 19 * 2 * 3 * 3, "head": n * 17 * 2 * 3}
    if name == "sequence":
        recurrent = n * 8 * 2 * 3 * 48 * (5 + 48)
        return {"encoder": recurrent, "decoder": recurrent, "head": n * 8 * 2 * 48 * 4}
    return {
        "encoder": n * 2 * 32 * 64,
        "router": n * 2 * 32 * 128,
        "@bmm": n * 2 * 32 * state["index"].size(1),
    }


def moment(values):
    p = (
        statistics.quantiles(values, n=100, method="inclusive")[94]
        if len(values) > 1
        else values[0]
    )
    return {
        "mean": statistics.fmean(values),
        "max": max(values),
        "min": min(values),
        "p95": p,
    }


def metrics(raw, ix):
    methods = raw["methods"]
    ref = methods["B1"]["decisions"]
    result = {}
    n = len(ix)
    for key, m in methods.items():
        failed = [raw["ids"][i] for i in ix if m["decisions"][i] != ref[i]]
        k = n - len(failed)
        z = 1.959963984540054
        center = (k + 0.5 * z * z) / (n + z * z)
        delta = z * math.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
        costs = [m["costs"][i] for i in ix]
        recovered = [methods["B0"]["costs"][i] - m["costs"][i] for i in ix]
        promoted = sum(raw["flops"][stage] for stage in m["mask"])
        triggered = 0
        if m["events"] is not None:
            events = [m["events"][i] for i in ix]
            triggered = sum(map(any, events))
            promoted *= sum(map(sum, events)) / sum(map(len, events))
        result[key] = {
            "failed_ids": failed,
            "matches": k,
            "n": n,
            "agreement_pct": k * 100 / n,
            "wilson95": [max(0.0, center - delta), min(1.0, center + delta)],
            "harm": moment(costs),
            "harm_recovered": moment(recovered),
            "total_cost": math.fsum(costs),
            "triggers": triggered,
            "promoted_pct": promoted / sum(raw["flops"].values()) * 100,
        }
    return result


def verify(root):
    def read(path):
        return json.loads((root / path).read_text())

    def verify_manifest(base, manifest):
        for path, sha in manifest.items():
            assert hashlib.sha256((base / path).read_bytes()).hexdigest() == sha, path

    verify_manifest(root, read("manifest.json"))
    verify_manifest(root, read("heldout_manifest.json"))
    verify_manifest(root / "public_pack", read("public_manifest.json"))
    config = read("config.json")
    verify_manifest(Path(__file__).resolve().parents[1], config["sources"])
    assert config["environment"]["tf32"] is False
    actual = {}
    count = 0
    for name, policy in config["policies"].items():
        is_blind = name == "blind"
        splits = (
            ["original", "9831", "101", "102", "103", "104"]
            if is_blind
            else ["discovery", "controls", "heldout_unseen"]
        )
        seen = set()
        ids = set()
        for s, split in enumerate(splits):
            label = f"{name}-{split}"
            raw = read(f"raw/{label}.json")
            held = s >= (1 if is_blind else 2)
            path = (
                f"heldout/{label if is_blind else name}.pt"
                if held
                else f"public_pack/{name}-{s}.pt"
            )
            rec = torch.load(root / path, weights_only=True)
            assert rec["ids"].tolist() == raw["ids"]
            assert [x.tolist() for x in rec["context"]] == raw["context"]
            if is_blind:
                assert raw["ids"] == list(range(1024, 5121) if held else range(1024))
            else:
                assert len(raw["ids"]) == (8, 64, 4096)[s]
                assert ids.isdisjoint(raw["ids"])
                ids.update(raw["ids"])
            hashes = [hash_row(row) for row in zip(*rec["inputs"], strict=True)]
            assert raw["hashes"] == hashes
            assert len(hashes) == len(set(hashes)) and seen.isdisjoint(hashes)
            seen.update(hashes)
            check(raw["flops"], flops(name, rec))
            n = len(hashes)
            count += n
            methods = raw["methods"]
            expected = {"B0", "B1", "SP-static", "SP-gated"} | (
                {"R4"} if is_blind else {"R1", "R2", "R3a", "R3b"}
            )
            assert set(methods) == expected
            for key, m in methods.items():
                if key in ("R3a", "R3b", "SP-static"):
                    assert m["mask"] == policy[key]["mask"]
                elif key in ("R1", "R2"):
                    assert m["mask"] == [policy["endpoint"]]
                else:
                    assert m["mask"] == ([] if key == "B0" else policy["sites"])
                assert (m["events"] is not None) == (key in ("R2", "SP-gated", "R4"))
                if m["events"] is not None:
                    assert len(m["events"]) == n
                    assert all(
                        len(x) == (8 if key == "R2" and name == "sequence" else 1)
                        for x in m["events"]
                    )
                costs = [
                    cost(name, y, row)
                    for y, row in zip(m["decisions"], zip(*raw["context"]), strict=True)
                ]
                check(m["costs"], costs)
            changed = [
                a != b
                for a, b in zip(
                    methods["B0"]["decisions"], methods["B1"]["decisions"], strict=True
                )
            ]
            if held or is_blind:
                prefix = f"{name}/{split}" if is_blind else name
                actual[prefix if is_blind else prefix + "/all"] = metrics(raw, range(n))
                for flag, tag in (
                    (True, "flips" if is_blind else "S3"),
                    (False, "controls" if is_blind else "S4"),
                ):
                    actual[f"{prefix}/{tag}"] = metrics(
                        raw, [i for i in range(n) if changed[i] == flag]
                    )
            else:
                assert sum(changed) == (8 if s == 0 else 0)
                actual[f"{name}/S{s + 1}"] = metrics(raw, range(n))
            if not held:
                for key in ("SP-static", "SP-gated"):
                    assert methods[key]["decisions"] == methods["B1"]["decisions"]
        batches = 1 if is_blind else 2
        for key in ("R3a", "R3b", "SP-static"):
            if key in policy:
                r = policy[key]
                assert r["forwards"] == batches * (4 + len(r["trials"]))
                assert any(
                    t["mask"] == sorted(r["mask"])
                    and not (t["missed"] + t["regressions"])
                    for t in r["trials"]
                )
        if not is_blind:
            r = policy["R2"]
            assert r["forwards"] == batches * (2 + len(r["trials"]))
            assert r["head_replays"] == sum(t["heads"] for t in r["trials"])
            assert (
                r["tau"]
                == min(
                    (t["wrong"][1], t["wrong"][0], t["replayed"], t["tau"])
                    for t in r["trials"]
                )[-1]
            )
        assert (
            policy["SP-gated"]["forwards"]
            == policy["SP-static"]["forwards"] + 2 + batches
        )
        assert policy["repro"]["status"] == 0 and policy["repro"]["seconds"] < 10
        assert policy["repro"]["output"] in (root / name / "run.log").read_text()
        assert all(any(t["errors"]) for t in policy["disjoint"])
        print(
            name,
            len(seen),
            "unique rows, measured matrix FLOPs, all masks, costs and discovery counts checked",
        )
    check(read("comparison_results.json"), actual)
    fresh = [actual["blind/" + key] for key in ("9831", "101", "102", "103", "104")]
    for key in fresh[0]:
        totals = {
            field: sum(batch[key][field] for batch in fresh)
            for field in ("n", "matches", "triggers", "total_cost")
        }
        print("fresh", key, totals)
    print(
        "relative replay reduction vs R4",
        1
        - sum(batch["SP-gated"]["triggers"] for batch in fresh)
        / sum(batch["R4"]["triggers"] for batch in fresh),
    )
    print("R4 repair and reusable AMP module lines, physical / nonblank noncomment")
    for source in (
        root / "archive/repair.py",
        Path(__file__).resolve().parents[1] / "src/switchpoint/autocast.py",
    ):
        lines = source.read_text().splitlines()
        print(
            source.name,
            len(lines),
            sum(
                bool(line.strip()) and not line.lstrip().startswith("#")
                for line in lines
            ),
        )
    print(
        "Verified",
        count,
        "rows,",
        len(actual),
        "slices,",
        sum(map(len, actual.values())),
        "method summaries including Wilson intervals and exact failure IDs",
    )
    print(
        "Archived R4 telemetry and independent process times cannot be reconstructed from decisions."
    )

    return actual


def tables(actual):
    print("# Independently recomputed slice metrics")
    print()
    print(
        "Intervals are row-level Wilson 95%. Cost and recovery are in each task’s units. "
        "Recovery is B0 cost less candidate cost. Dynamic FLOPs count FP32 work as a share of one full forward. "
        "Trigger counts apply only to runtime gates."
    )
    for label, methods in actual.items():
        print()
        print("##", label)
        print()
        print(
            "| Method | Exact | Wilson % | Triggered | FP32 % | Total cost | Mean cost | Mean recovery | p95 | Max | Min |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for method, row in methods.items():
            lwr, upr = row["wilson95"]
            rec = row["harm_recovered"]
            triggered = row["triggers"] if method in ("R2", "SP-gated", "R4") else "—"
            print(
                f"| {method} | {row['matches']}/{row['n']} | {lwr * 100:.3f}–{upr * 100:.3f} | {triggered} "
                f"| {row['promoted_pct']:.4f} | {row['total_cost']:.6g} | {row['harm']['mean']:.6g} "
                f"| {rec['mean']:.6g} | {rec['p95']:.6g} | {rec['max']:.6g} | {rec['min']:.6g} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--tables", action="store_true", help="Print Markdown tables to stdout"
    )
    args = parser.parse_args()
    if args.tables:
        import contextlib
        import sys

        with contextlib.redirect_stdout(sys.stderr):
            result = verify(args.root)
        tables(result)
    else:
        verify(args.root)
