"""One preregistered vision run and offline deployment accounting.

Run with --help for the standalone break-even calculator,
the optional local CUDA study and offline analysis of recorded measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import signal
import statistics as st
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

if __package__:
    from ._checksum import file_sha256 as sha
else:  # Direct script invocation.
    from _checksum import file_sha256 as sha

ENGINE_ID_SHA256 = "e1081a26ab6ffd8e42d8659d3d41396f29a2cfa0e7ab2ff688d5b68a9d88f3c5"
LOCK = "6fe583b12eac69e0115d8fc02cf735bf45a2cede952c9fc54fb11314ccdd4fe8"
STOCK = ("B1", "B1-tf32", "B0", "F16", "R1", "R2")
SOURCES = {
    "vit.pth": (
        "https://download.pytorch.org/models/vit_b_16-c867db91.pth",
        "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9",
        346328529,
    ),
    "data": (
        "https://huggingface.co/datasets/frgfm/imagenette/resolve/"
        "7436da8254e74379ed1da50c7baec5f45682772b/320px/validation-00000-of-00001.parquet",
        "a1aaa9927c359a5e02cb73666a54fae38347cd70145a67c3c784e4ba0c068cff",
        102539096,
    ),
}
LABELS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
PARTS = {"dev": ("S1", "S2"), "held": ("S3", "S4")}
PRE = ("vision", "sentiment", "autocomplete")
SMALL = ("radio", "retrieval", "sequence", "braking", "blind")
SCALE = ("G1", "G2")
SERVICES = ("exact", "gross", "net")


def load(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def vision_indices():
    """Recreate the ordered split and check it against the preregistered file."""
    order = list(range(3925))
    random.Random(42626).shuffle(order)
    indices = {f"S{i + 1}": order[960 * i : 960 * (i + 1)] for i in range(4)}
    digest = hashlib.sha256(json.dumps(indices, indent=1).encode()).hexdigest()
    assert digest == "b95d7004aacee5d6688318fa5923719ea85014b56887e6e78c31fb64fe12baa1"
    return indices


def outcome(rows, name):
    n = len(rows)
    flips = sum(r[name] != r["B1"] for r in rows)
    harm = sum(r["B1"] == r["label"] != r[name] for r in rows)
    gains = sum(r["B1"] != r["label"] == r[name] for r in rows)
    return dict(
        n=n,
        flips=flips,
        harm=harm,
        gains=gains,
        neutral=flips - harm - gains,
        unchanged=n - flips,
        cost=sum(r[name] != r["label"] for r in rows),
        lost_B0=sum(r["B0"] == r["label"] != r[name] for r in rows),
        regressions=sum(r["B0"] == r["B1"] != r[name] for r in rows),
    )


def gates(dev):
    med = {m: dev["timing"][m]["ms"] for m in STOCK}
    scores = dev["scores"]
    a = [m for m in ("B0", "F16") if all(med[b] / med[m] > 1.15 for b in STOCK[:2])]
    fixes = {k: [m for m in STOCK[1:] if not scores[m][k]] for k in ("flips", "harm")}
    b = {k: [m for m in a if scores[m][k] and not fixes[k]] for k in fixes}
    passing = [m for m in a if any(m in s for s in b.values())]
    return dict(
        A=a, zero_failure=fixes, B=b, candidate=min(passing, key=med.get, default=None)
    )


def fetch(name):
    import urllib.request

    t = time.monotonic()
    url, digest, n = SOURCES[name]
    file = Path(name)
    with urllib.request.urlopen(url, timeout=25) as resp, file.open("xb") as f:
        while part := resp.read(2**20):
            f.write(part)
    if sha(file) != digest or file.stat().st_size != n:
        raise ValueError(f"Unexpected content for {name}")
    return dict(
        source="https", url=url, sha256=digest, bytes=n, seconds=time.monotonic() - t
    )


def discover(torch, model, batches, fast):
    """Reached exclusively via positive dev gates. Keep the original model intact."""

    def alarm(*_):
        raise TimeoutError("discovery cap")

    from switchpoint import autocast_problem

    meta = dict(engine="installed", candidate=fast, requests=len(batches))
    plan = problem = None
    torch.cuda.synchronize()
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(100)
    start = time.perf_counter_ns()
    try:
        problem = autocast_problem(
            model,
            batches[0],
            lambda x: x.argmax(-1),
            examples=batches[1:],
            fast_dtype=fast,
        )
        meta["backend"] = type(problem).__name__
        plan = problem.solve()
        meta.update(
            promoted=plan.promoted, trials=plan.trials, minimality=plan.minimality
        )
    except Exception as exc:
        meta["failure"] = repr(exc)
    finally:
        signal.alarm(0)
        torch.cuda.synchronize()
        meta["wall_ns"] = time.perf_counter_ns() - start
        meta["forwards"] = getattr(problem, "forwards", None)
    return plan, meta


def phase(torch, model, rows, batches, plan=None):
    assert len(batches) == 30 and len(rows) == 1920
    head = model.heads.head
    methods = STOCK + (("auto",) if plan else ())

    def setup(m):
        torch.backends.cuda.matmul.allow_tf32 = m == "B1-tf32"
        torch.backends.cudnn.allow_tf32 = m == "B1-tf32"
        assert (
            torch.backends.cuda.matmul.allow_tf32
            == torch.backends.cudnn.allow_tf32
            == (m == "B1-tf32")
        )
        if m in ("R1", "R2"):
            model.heads.head = promote
        else:
            model.heads.head = head

    class Head(torch.nn.Module):
        def forward(self, x):
            with torch.autocast("cuda", enabled=False):
                if self.method == "R1":
                    return head(x.float())
            y = head(x)
            with torch.autocast("cuda", enabled=False):
                y = y.float()
                top = y.topk(2, dim=-1).values
                self.flags = (top[:, 0] - top[:, 1]) <= 0.10
                ids = self.flags.nonzero().flatten()
                if len(ids):
                    y.index_copy_(0, ids, head(x.index_select(0, ids).float()))
                return y

    promote = Head().eval()

    def call(m, x, check=False):
        dtype = (
            plan.problem.dtype
            if m == "auto"
            else torch.float16
            if m == "F16"
            else torch.bfloat16
        )
        with torch.autocast("cuda", dtype=dtype, enabled=m not in STOCK[:2]):
            scores = plan(x) if m == "auto" else model(x)
            pred = scores.argmax(-1)
        if check:
            assert scores.shape == (64, 1000) and torch.isfinite(scores).all().item()
        return pred

    timings = {}
    sync = torch.cuda.synchronize
    try:
        for m in methods:
            setup(m)
            promote.method = m
            for i, x in enumerate(batches):
                values = call(m, x, True).tolist()
                for r, y in zip(rows[i * 64 : (i + 1) * 64], values, strict=True):
                    r[m] = y
                if m == "R2":
                    for r, flag in zip(
                        rows[i * 64 : (i + 1) * 64], promote.flags.tolist(), strict=True
                    ):
                        r["trigger"] = flag
            print("SCORED", m, flush=True)
        for order, names in enumerate((methods, methods[::-1])):
            for m in names:
                setup(m)
                promote.method = m
                for i in range(5):
                    call(m, batches[i])
                sync()
                torch.cuda.reset_peak_memory_stats()
                resident = torch.cuda.memory_allocated()
                ns = []
                for x in batches[15 * order : 15 * (order + 1)]:
                    sync()
                    start = time.perf_counter_ns()
                    call(m, x)
                    sync()
                    ns.append(time.perf_counter_ns() - start)
                peak = torch.cuda.max_memory_allocated()
                t = timings.setdefault(m, dict(orders=[]))
                t["orders"].append(
                    dict(
                        ns=ns,
                        ms=st.median(ns) / 1e6,
                        peak_bytes=peak,
                        resident_bytes=resident,
                        tf32=torch.backends.cuda.matmul.allow_tf32,
                    )
                )
                t["ms"] = st.median([v for p in t["orders"] for v in p["ns"]]) / 1e6
                t["peak"] = max(p["peak_bytes"] for p in t["orders"]) / 2**20
                print("TIMED", order, m, t["ms"], flush=True)
    finally:
        setup("B1")
    return dict(
        rows=rows, timing=timings, scores={m: outcome(rows, m) for m in methods}
    )


def vision():
    import concurrent.futures
    import traceback

    start = time.monotonic()
    out = {"protocol": LOCK, "engine": "installed", "status": "incomplete"}

    def publish():
        out["elapsed"] = time.monotonic() - start
        with zipfile.ZipFile("delivery.tmp", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("results.json", json.dumps(out, default=str))
            for key in PARTS:
                if key in out:
                    rows = out[key]["rows"]
                    buf = io.StringIO()
                    writer = csv.DictWriter(buf, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                    z.writestr(key + ".csv", buf.getvalue())
        os.replace("delivery.tmp", "delivery.zip")

    try:
        os.environ.update(
            CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
        )
        indices = vision_indices()
        Path("indices.json").write_text(json.dumps(indices, indent=1))
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The vision study requires a local CUDA device")
        import pyarrow.parquet as pq
        import torchvision
        from PIL import Image

        torch.set_num_threads(1)
        torch.manual_seed(42626)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        out["env"] = dict(
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            torchvision=torchvision.__version__,
            python=sys.version,
            workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
            deterministic=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            benchmark=torch.backends.cudnn.benchmark,
        )
        print("ENV", out["env"], flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            downloads = {n: executor.submit(fetch, n) for n in SOURCES}
            out["downloads"] = {n: f.result() for n, f in downloads.items()}
        begun = time.monotonic()
        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
        assert weights.url == SOURCES["vit.pth"][0]
        model = torchvision.models.vit_b_16(weights=None)
        model.load_state_dict(
            torch.load("vit.pth", weights_only=True, map_location="cpu"), strict=True
        )
        assert sum(p.numel() for p in model.parameters()) == 86567656
        model.eval().cuda()
        transform = weights.transforms()
        table = pq.read_table("data", use_threads=False)
        assert len(table) == 3925
        torch.cuda.synchronize()
        out["model_and_data_s"] = time.monotonic() - begun
        out["transform"] = repr(transform)
        plan = None
        with torch.no_grad():
            for stage, splits in PARTS.items():
                t = time.monotonic()
                rows, batches, buffer = [], [], []
                for split in splits:
                    for i in indices[split]:
                        data = table["image"][i].as_py()["bytes"]
                        with Image.open(io.BytesIO(data)) as image:
                            tensor = transform(image.convert("RGB"))
                        label = table["label"][i].as_py()
                        rows.append(
                            dict(
                                row=i,
                                split=split,
                                label=LABELS[label],
                                label_id=label,
                                image=hashlib.sha256(data).hexdigest(),
                                digest=hashlib.sha256(
                                    tensor.numpy().tobytes()
                                ).hexdigest(),
                            )
                        )
                        buffer.append(tensor)
                        if len(buffer) == 64:
                            batches.append(torch.stack(buffer).cuda())
                            buffer.clear()
                torch.cuda.synchronize()
                out[stage + "_prep_s"] = time.monotonic() - t
                print("STAGE", stage, out[stage + "_prep_s"], flush=True)
                out[stage] = phase(torch, model, rows, batches, plan)
                if stage == "dev":
                    out["gates"] = gates(out["dev"])
                    print("GATES", out["gates"], flush=True)
                    publish()
                    pick = out["gates"]["candidate"]
                    if pick:
                        fast = torch.bfloat16 if pick == "B0" else torch.float16
                        plan, out["discovery"] = discover(torch, model, batches, fast)
                        print("DISCOVERY", out["discovery"].get("forwards"), flush=True)
                        publish()
        out["status"] = "complete"
    except BaseException:
        out["error"] = traceback.format_exc()
        raise
    finally:
        publish()
        print("EXIT", out["status"], flush=True)


def crossing(seconds, stock, repair):
    if stock is None or repair is None:
        return "missing"
    saved = Fraction(str(stock)) - Fraction(str(repair))
    if saved <= 0:
        return "infinity"
    if seconds is None:
        return "untimed"
    return math.ceil(Fraction(str(seconds)) * 1000 / saved)


def eligible(service, policy, ref):
    if service == "exact":
        return policy["flips"] == 0
    if service == "gross":
        return policy["harm"] == 0
    return policy["cost"] <= ref["cost"]


def records(root, include_new):
    """Use only the specified evidence. Never transfer latency between devices."""
    wave = root / "l4"
    cold = load(root / "cpu/raw.json")
    assert hashlib.sha256(cold["engine"].encode()).hexdigest() == ENGINE_ID_SHA256
    frozen = root / "frozen"
    cpu = load(frozen / "config.json")["policies"]
    timings = {}
    costs = []

    def add(
        name,
        device,
        group,
        order,
        policy,
        batch,
        n,
        flips,
        harm,
        gains,
        cost,
        ms,
        peak=None,
    ):
        key = (name, device, group, order)
        timings.setdefault(key, {})[policy] = dict(
            batch=batch,
            n=n,
            flips=flips,
            harm=harm,
            gains=gains,
            cost=cost,
            ms=ms,
            peak=peak,
        )

    def entry(m, device, policy, seconds, forwards, note, setup=None, fx=None):
        costs.append(
            dict(
                model=m,
                device=device,
                policy=policy,
                seconds=seconds,
                forwards=forwards,
                scope=note,
                load_s=setup,
                diagnostic_fx_s=fx,
            )
        )

    for r in read_csv(wave / "measurements.csv"):
        m = r["model"]
        add(
            m,
            "L4",
            r["group"],
            r["order"],
            r["policy"],
            16 if m in PRE else int(r["n"]),
            int(r["n"]),
            int(r["flips"]),
            int(r["harm"]),
            int(r["gains"]),
            float(r["cost"]),
            float(r["wall_p50_ms"]),
            float(r["peak_mib"]),
        )
    for m in SMALL + SCALE + PRE:
        d = load(wave / "raw" / (m + ".json"))
        if m in SMALL:
            entry(
                m,
                "L4",
                "SP-static + SP-gated",
                d["discovery_s"],
                d["native_fit"]["forwards"],
                "Joint solve and gate"
                + (
                    f" including R2 ({d['R2']['forwards']} additional forwards)"
                    if m != "blind"
                    else " with fixed R2"
                ),
            )
            for p in ("SP-static", "SP-gated", "R2"):
                if p in cpu[m]:
                    a = cpu[m][p]
                    entry(
                        m,
                        "CPU2",
                        p,
                        a["seconds"],
                        a["forwards"],
                        "Cumulative through gate fit" if p == "SP-gated" else "Fit",
                    )
            for path in sorted((frozen / "raw").glob(m + "-*.json")):
                x = load(path)
                ref = x["methods"]["B1"]
                for k, v in x["methods"].items():
                    pairs = list(zip(v["costs"], ref["costs"], strict=True))
                    add(
                        m,
                        "CPU2",
                        path.stem[len(m) + 1 :],
                        "functional",
                        k,
                        len(pairs),
                        len(pairs),
                        sum(
                            a != b
                            for a, b in zip(
                                v["decisions"], ref["decisions"], strict=True
                            )
                        ),
                        sum(a > b for a, b in pairs),
                        sum(a < b for a, b in pairs),
                        sum(v["costs"]),
                        None,
                    )
        elif m in SCALE:
            s = cold["scale"][m]
            for device, v in (("L4", d["auto"]), ("CPU3C", s["plan"])):
                entry(
                    m,
                    device,
                    "auto" if device == "L4" else "SP",
                    v["wall_s"],
                    v["forwards"],
                    "Construct and solve, " + v["backend"],
                )
            for group in ("dev", "held"):
                x = s[group]
                ref = x["policies"]["B1"]["decisions"]
                for k, v in x["policies"].items():
                    y = v["decisions"]
                    pairs = list(zip(x["labels"], ref, y, strict=True))
                    add(
                        m,
                        "CPU3C",
                        group,
                        "single",
                        k,
                        len(y),
                        len(y),
                        sum(a != b for _, a, b in pairs),
                        sum(t == a != b for t, a, b in pairs),
                        sum(t != a and t == b for t, a, b in pairs),
                        sum(t != b for t, _, b in pairs),
                        1000 * v["wall_s"],
                    )
        else:
            older = load(root / "paired" / m / "results.json")
            newer = cold["models"][m]["results"]
            for device, result in (("L4", d), ("CPU2D", older), ("CPU3C", newer)):
                v = result["discovery"]
                state = (
                    "failed"
                    if "solver_failure" in v
                    else "solved"
                    if v.get("promoted")
                    else "empty mask"
                )
                entry(
                    m,
                    device,
                    "SP" if device == "CPU3C" else "legacy",
                    v["solve_wall_s"],
                    v.get("forwards"),
                    v["commit"][:8] + " " + state,
                    result.get("load_s"),
                    v.get("fx_s"),
                )
                if device != "L4":
                    for k, r in result["summary"]["heldout"].items():
                        add(
                            m,
                            device,
                            "heldout",
                            "median",
                            k,
                            16,
                            r["paired"],
                            r["flips"],
                            r["harm"],
                            r["gains"],
                            r["misses"],
                            r["p50_ms"],
                        )
    if include_new:
        d = load(root / "raw/results.json")
        if d["status"] != "complete":
            raise ValueError("Incomplete run")
        device = d["env"]["gpu"]
        v = d.get("discovery", {})
        entry(
            "ViT-B/16",
            device,
            "auto",
            v["wall_ns"] / 1e9 if v else None,
            v.get("forwards"),
            "gated off" if not v else ("failed" if "failure" in v else "solve"),
            d["model_and_data_s"],
        )
        for stage in PARTS:
            for k, t in d[stage]["timing"].items():
                s = d[stage]["scores"][k]
                for order, ms, peak in [("pooled", t["ms"], t["peak"])] + [
                    (u, p["ms"], p["peak_bytes"] / 2**20)
                    for u, p in zip(("primary", "reverse"), t["orders"], strict=True)
                ]:
                    add(
                        "ViT-B/16",
                        device,
                        stage,
                        order,
                        k,
                        64,
                        s["n"],
                        s["flips"],
                        s["harm"],
                        s["gains"],
                        s["cost"],
                        ms,
                        peak,
                    )
    return timings, costs


def account(root, include_new):
    groups, cold = records(root, include_new)
    costs = {(x["model"], x["device"], x["policy"]): x["seconds"] for x in cold}
    write_csv(root / "cold.csv", cold)
    policies = []
    pay = []
    for (m, dev, g, o), block in groups.items():
        env = dict(model=m, device=dev, group=g, order=o)
        for method, r in block.items():
            policies.append(
                dict(
                    **env,
                    policy=method,
                    **r,
                    **{s: eligible(s, r, block["B1"]) for s in SERVICES},
                )
            )
        for service in SERVICES:

            def valid(k, service=service, block=block):
                return eligible(service, block[k], block["B1"])

            choices = [k for k in (*STOCK, "R3") if k in block and valid(k)]
            measured = [k for k in choices if block[k]["ms"] is not None]
            winner = min(measured, key=lambda k: block[k]["ms"], default=None)
            repairs = [
                k
                for k in ("auto", "SP", "SP-static", "SP-gated", "SP-capacity")
                if k in block
            ]
            for k in repairs or ["absent"]:
                t = block.get(k, {})
                ref = block.get(winner, {})
                seconds = costs.get((m, dev, k))
                n = (
                    "absent"
                    if not t
                    else "inadmissible"
                    if not valid(k)
                    else crossing(seconds, ref["ms"] if ref else None, t["ms"])
                )
                pay.append(
                    dict(
                        **env,
                        service=service,
                        acceptable_stock=" ".join(choices),
                        stock=winner,
                        stock_ms=ref.get("ms"),
                        stock_mib=ref.get("peak"),
                        repair=k,
                        repair_ms=t.get("ms"),
                        repair_mib=t.get("peak"),
                        discovery_s=seconds,
                        N=n,
                    )
                )
    write_csv(root / "policies.csv", policies)
    write_csv(root / "payback.csv", pay)
    counter = []
    for m in SCALE:
        d = load(root / "l4/raw" / (m + ".json"))
        for order in ("primary", "reverse"):
            block = groups[m, "L4", "profile", order]
            for rival in ("B1", "B1-tf32", "B0", "SP-static" if m == "G1" else "read"):
                b = block[rival]
                a = block["auto"]
                seconds = d["auto"]["wall_s"]
                counter.append(
                    dict(
                        model=m,
                        order=order,
                        baseline=rival,
                        flips=b["flips"],
                        harm=b["harm"],
                        stock_ms=b["ms"],
                        auto_ms=a["ms"],
                        discovery_s=seconds,
                        N=crossing(seconds, b["ms"], a["ms"]),
                        ms_saved=b["ms"] - a["ms"],
                    )
                )
    write_csv(root / "comparators.csv", counter)
    # Sensitivity to timing order and drift. Every contiguous 10-request window
    # (nonoverlapping) on each side contributes one median. Hold discovery fixed.
    windows = []
    for m in SCALE:
        data = load(root / "l4/raw" / (m + ".json"))
        for order in ("primary", "reverse"):
            times = data["timings" if order == "primary" else "reverse"]

            def blocks(k, times=times):
                v = times[k]["wall"]["samples_ms"]
                return [st.median(v[i : i + 10]) for i in range(0, 100, 10)]

            rival = "B1" if m == "G1" else "B1-tf32"
            for i, b in enumerate(blocks(rival)):
                for j, a in enumerate(blocks("auto")):
                    seconds = data["auto"]["wall_s"]
                    windows.append(
                        dict(
                            model=m,
                            order=order,
                            stock=rival,
                            stock_window=i,
                            auto_window=j,
                            stock_ms=b,
                            auto_ms=a,
                            discovery_s=seconds,
                            N=crossing(seconds, b, a),
                        )
                    )
    write_csv(root / "sensitivity.csv", windows)
    if include_new:
        split_results, speedups = [], []
        run = load(root / "raw/results.json")
        for stage, splits in PARTS.items():
            timings = run[stage]["timing"]
            for split in splits:
                rows = [r for r in run[stage]["rows"] if r["split"] == split]
                for k in timings:
                    split_results.append(
                        dict(
                            stage=stage,
                            split=split,
                            policy=k,
                            **outcome(rows, k),
                            head_replays=sum(r["trigger"] for r in rows)
                            if k == "R2"
                            else 0,
                        )
                    )
            for k in ("B0", "F16"):
                for ref in ("B1", "B1-tf32"):
                    a, b = timings[k], timings[ref]
                    speedups.append(
                        dict(
                            stage=stage,
                            candidate=k,
                            reference=ref,
                            pooled=b["ms"] / a["ms"],
                            primary=b["orders"][0]["ms"] / a["orders"][0]["ms"],
                            reverse=b["orders"][1]["ms"] / a["orders"][1]["ms"],
                        )
                    )
        write_csv(root / "splits.csv", split_results)
        write_csv(root / "speed.csv", speedups)
    print(
        "Accounting",
        len(groups),
        "contexts",
        len(policies),
        "policies",
        len(pay),
        "payback rows",
    )
    for r in pay:
        if r["service"] == "exact" and r["repair"] == "auto" and r["device"] == "L4":
            print(r)


def cli():
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    calc = commands.add_parser("crossing", help="first batch that covers discovery")
    calc.add_argument("discovery_s", type=Fraction)
    calc.add_argument("stock_ms", type=Fraction)
    calc.add_argument("repair_ms", type=Fraction)
    for name, help_text in (
        ("vision", "run ViT on local CUDA in a new directory (downloads 449 MB)"),
        ("existing", "build historical CSVs without ViT"),
        ("account", "build historical CSVs including ViT"),
        ("verify", "check CSVs against the original measurements"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "crossing":
        if min(args.discovery_s, args.stock_ms, args.repair_ms) < 0:
            parser.error("timings must be nonnegative")
        print(crossing(args.discovery_s, args.stock_ms, args.repair_ms))
        return
    root = args.directory.resolve()
    if args.action == "vision":
        root.mkdir()
        os.chdir(root)
        vision()
    elif args.action in ("account", "existing"):
        account(root, args.action == "account")
    else:
        verify(root)


# Independent readback. This section also runs alone via python -I on stdin.
def verify(root):
    """Derive all reference values from files, independently of the accounting code."""
    import csv
    import hashlib
    import json
    import math
    import statistics
    import zipfile
    from collections import defaultdict
    from decimal import Decimal

    def read(path):
        return json.loads(path.read_bytes())

    def table(path):
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    def same(a, b):
        if a is None or b is None:
            assert (a or "") == (b or ""), (a, b)
        else:
            assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-8), (a, b)

    wave = root / "l4"
    historical = table(wave / "measurements.csv")
    observed = {
        (x["model"], x["group"], x["order"], x["policy"]): x for x in historical
    }
    assert len(historical) == len(observed) == 175
    ledger = defaultdict(dict)
    for x in table(root / "policies.csv"):
        e = x["model"], x["device"], x["group"], x["order"]
        assert x["policy"] not in ledger[e]
        ledger[e][x["policy"]] = x
    checked = set()

    def check_row(e, k, values):
        row = ledger[e][k]
        for key, value in values.items():
            if key in row:
                same(row[key], value)
        checked.add((e, k))

    def derive(y, c, trigger=None):
        n = len(y["B1"])
        assert all(len(ys) == len(c[k]) == n for k, ys in y.items())
        delta = {k: {i for i in range(n) if ys[i] != y["B1"][i]} for k, ys in y.items()}
        stats = {}
        for k, idx in delta.items():
            harms = sum(u > v for u, v in zip(c[k], c["B1"]))
            wins = sum(u < v for u, v in zip(c[k], c["B1"]))
            stats[k] = dict(
                n=n,
                flips=len(idx),
                fixed=len(delta["B0"] - idx),
                regressions=len(idx - delta["B0"]),
                controls=n - len(delta["B0"]),
                harm=harms,
                gains=wins,
                neutral=len(idx) - harms - wins,
                unchanged=n - len(idx),
                cost=math.fsum(c[k]),
                lost_correct_B0=sum(x > 0 and z == 0 for x, z in zip(c[k], c["B0"])),
            )
            if trigger and trigger.get(k) is not None:
                flags = {
                    i
                    for i, x in enumerate(trigger[k])
                    if (any(x) if isinstance(x, list) else x)
                }
                stats[k].update(
                    replayed=len(flags), false_triggers=len(flags - delta["B0"])
                )
        return stats

    def classification(rows, methods):
        y = {k: [r[k] for r in rows] for k in methods}
        return derive(
            y,
            {
                k: [int(x != r["label"]) for x, r in zip(vals, rows)]
                for k, vals in y.items()
            },
            {
                k: [r[k + "_gate"] for r in rows]
                for k in ("R2", "R3")
                if k + "_gate" in rows[0]
            },
        )

    def summarize(m, report, rows):
        for split, record in report["summary"].items():
            parts = {
                "dev": ("S1", "S2"),
                "heldout": ("S3", "S4"),
                "all": ("S1", "S2", "S3", "S4"),
            }.get(split, (split,))
            result = classification([r for r in rows if r["split"] in parts], record)
            for k, stats in result.items():
                for key, val in stats.items():
                    attr = dict(cost="misses", fixed="repaired", n="paired").get(
                        key, key
                    )
                    if attr in record[k]:
                        same(record[k][attr], val)
                ts = [
                    r["ms"]
                    for r in report["policies"][k]["requests"]
                    if r["split"] in parts
                ]
                same(statistics.median(ts), record[k]["p50_ms"])
            if split == "heldout":
                held = result
        return held

    def wall(m, g, order, times, scores):
        assert set(scores) == set(times)
        for k, t in times.items():
            r = observed.pop((m, g, order, k))
            for key, val in scores[k].items():
                if key in r:
                    same(r[key], val)
            for a in ("replayed", "false_triggers"):
                assert (a in scores[k]) == bool(r[a])
            for a in ("allow_tf32", "cudnn_allow_tf32"):
                assert t[a] == (k == "B1-tf32") and str(t[a]) == r[a]
            assert (
                t["iterations"] == int(r["iterations"]) == 100
                and t["warmup"] == int(r["warmup"]) == 20
            )
            for a in ("peak_mib", "resident_mib", "transient_mib"):
                same(t[a], r[a])
            same(t["peak_mib"], t["resident_mib"] + t["transient_mib"])
            for prefix in ("event", "wall"):

                def data(policy, prefix=prefix):
                    point = times[policy]
                    return point if prefix == "event" else point["wall"]

                def median(policy):
                    return statistics.median(data(policy)["samples_ms"])

                raw = data(k)["samples_ms"]
                assert len(raw) == 100 and min(raw) > 0
                q = statistics.quantiles(raw, n=100, method="inclusive")
                for field, val in {
                    "p50_ms": median(k),
                    "iqr_ms": q[74] - q[24],
                    "p95_ms": q[94],
                    "speedup_vs_B1": median("B1") / median(k),
                    "speedup_vs_B1-tf32": median("B1-tf32") / median(k),
                    "overhead_vs_B0_pct": 100 * (median(k) / median("B0") - 1),
                }.items():
                    same(data(k)[field], val)
                    same(r[prefix + "_" + field], val)
            check_row(
                (m, "L4", g, order),
                k,
                dict(**scores[k], ms=median(k), peak=t["peak_mib"]),
            )

    for name in ("development", "scale", "pretrained"):
        env = read(wave / "raw" / (name + ".env.json"))
        assert (
            env["gpu"] == "NVIDIA L4"
            and not env["matmul"]["allow_tf32"]
            and not env["cudnn_allow_tf32"]
        )
    cpu = read(root / "cpu/raw.json")
    cpu2 = root / "frozen"
    config = read(cpu2 / "config.json")["policies"]
    D = {(r["model"], r["device"], r["policy"]): r for r in table(root / "cold.csv")}

    def discovery(m, device, method, s, f):
        entry = D[m, device, method]
        assert entry["seconds"] == ("" if s is None else str(s))
        assert entry["forwards"] == ("" if f is None else str(f))

    for m in ("G1", "G2", "radio", "sequence", "retrieval", "blind", "braking"):
        d = read(wave / "raw" / (m + ".json"))
        scale = "auto" in d
        if scale:
            for device, data in (("CPU3C", cpu["scale"][m]["plan"]), ("L4", d["auto"])):
                discovery(
                    m,
                    device,
                    "auto" if device == "L4" else "SP",
                    data["wall_s"],
                    4 + len(data["trials"]),
                )
            for part in ("held", "dev"):
                sample = cpu["scale"][m][part]
                y = {k: r["decisions"] for k, r in sample["policies"].items()}
                scores = derive(
                    y,
                    {
                        k: [
                            int(a != b)
                            for a, b in zip(sample["labels"], ys, strict=True)
                        ]
                        for k, ys in y.items()
                    },
                )
                for k, row in scores.items():
                    check_row(
                        (m, "CPU3C", part, "single"),
                        k,
                        dict(**row, ms=sample["policies"][k]["wall_s"] * 1000),
                    )
        else:
            discovery(
                m,
                "L4",
                "SP-static + SP-gated",
                d["discovery_s"],
                d["native_fit"]["forwards"],
            )
            for k in ("SP-static", "SP-gated", "R2"):
                if k in config[m]:
                    t = config[m][k]
                    discovery(m, "CPU2", k, t["seconds"], t["forwards"])
            for path in (cpu2 / "raw").glob(m + "-*.json"):
                methods = read(path)["methods"]
                scores = derive(
                    {k: a["decisions"] for k, a in methods.items()},
                    {k: a["costs"] for k, a in methods.items()},
                )
                for k, row in scores.items():
                    check_row(
                        (m, "CPU2", path.stem[len(m) + 1 :], "functional"), k, row
                    )
        for name, block in ({"profile": d} if scale else d["rows"]).items():
            assert not block["errors"]
            methods = block["results"]
            a = block.get("context", [block.get("target")])

            def penalty(i, y, m=m, a=a):
                if m == "braking":
                    return max(0, 2 * a[0][i] - a[1][i] - y)
                if isinstance(y, list):
                    return sum(v != w for v, w in zip(y, a[0][i], strict=True))
                return int(a[0][i] != y)

            y = {k: b["decisions"] for k, b in methods.items()}
            c = {k: [penalty(i, p) for i, p in enumerate(v)] for k, v in y.items()}
            stats = derive(y, c, {k: b["triggers"] for k, b in methods.items()})
            for k, vals in c.items():
                for cost, old in zip(vals, methods[k]["costs"], strict=True):
                    same(cost, old)
                if k == "R4":
                    stats[k]["replayed"] = methods[k]["replayed"]
                for attr in ("flips", "fixed", "regressions"):
                    same(stats[k][attr], methods[k][attr])
            wall(m, name, "primary", block["timings"], stats)
            if scale:
                wall(m, name, "reverse", block["reverse"], stats)
    for m in ("vision", "sentiment", "autocomplete"):
        x = read(wave / "raw" / (m + ".json"))
        old = root / "paired" / m
        prior = table(old / "outcomes.csv")
        for a, b, c in zip(x["rows"], prior, cpu["models"][m]["rows"], strict=True):
            for key in ("split", "offset", "row", "digest", "label"):
                assert str(a[key]) == b[key] == str(c[key])
        data = summarize(m, x, x["rows"])
        wall(
            m,
            "heldout",
            "primary",
            {k: v["cuda"] for k, v in x["policies"].items()},
            data,
        )
        d = x["discovery"]
        discovery(m, "L4", "legacy", d["solve_wall_s"], None)
        for device, result, rows in (
            ("CPU2D", read(old / "results.json"), prior),
            ("CPU3C", cpu["models"][m]["results"], cpu["models"][m]["rows"]),
        ):
            d = result["discovery"]
            discovery(
                m,
                device,
                "legacy" if device == "CPU2D" else "SP",
                d["solve_wall_s"],
                d.get("forwards"),
            )
            if device in ("CPU2D", "CPU3C"):
                rows = [
                    {
                        k: (s if k in ("split", "digest") else int(s))
                        for k, s in r.items()
                    }
                    for r in rows
                ]
            data = summarize(m, result, rows)
            for k, row in data.items():
                check_row(
                    (m, device, "heldout", "median"),
                    k,
                    dict(**row, ms=result["summary"]["heldout"][k]["p50_ms"]),
                )
    assert not observed
    print(
        "L4 175/175 records. 17,500 event and 17,500 synchronized samples. All decision costs, held-out joins, summaries and memory matched."
    )

    if (root / "raw/results.json").exists():
        with zipfile.ZipFile(root / "delivery.zip") as z:
            assert z.testzip() is None and set(z.namelist()) == {
                "results.json",
                "dev.csv",
                "held.csv",
            }
            for fn in z.namelist():
                assert (root / "raw" / fn).read_bytes() == z.read(fn)
        h = lambda name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        res = read(root / "raw/results.json")
        assert res["status"] == "complete" and res["lock"] == h("PREREGISTRATION.md")
        assert res["engine"] == cpu["engine"]
        assert res["downloads"]["vit.pth"]["sha256"] == h("vit.pth")
        assert res["downloads"]["data"]["sha256"] == h("data")
        indices = read(root / "indices.json")
        with zipfile.ZipFile(root / "bundle.zip") as z:
            assert z.read("indices.json") == (root / "indices.json").read_bytes()
        ids, images, tensors = set(), set(), set()
        split_table = {(r["split"], r["policy"]): r for r in table(root / "splits.csv")}
        speed_table = {
            (r["stage"], r["candidate"], r["reference"]): r
            for r in table(root / "speed.csv")
        }
        for phase, splits in (("dev", ["S1", "S2"]), ("held", ["S3", "S4"])):
            raw = res[phase]
            rows = raw["rows"]
            assert len(rows) == 1920
            assert [r["row"] for r in rows] == indices[splits[0]] + indices[splits[1]]
            for r, b in zip(rows, table(root / "raw" / (phase + ".csv")), strict=True):
                assert b == {k: str(v) for k, v in r.items()}
                assert r["row"] not in ids and r["row"] in indices[r["split"]]
                assert (
                    r["label"]
                    == [0, 217, 482, 491, 497, 566, 569, 571, 574, 701][r["label_id"]]
                )
                ids.add(r["row"])
                images.add(r["image"])
                tensors.add(r["digest"])
            for split in splits:
                sample = [r for r in rows if r["row"] in indices[split]]
                assert len(sample) == 960
                for k, counts in classification(sample, raw["timing"]).items():
                    record = split_table.pop((split, k))
                    assert record["stage"] == phase
                    for field, value in record.items():
                        if field in {"stage", "split", "policy"}:
                            continue
                        if field == "head_replays":
                            assert int(value) == sum(
                                k == "R2" and r["trigger"] for r in sample
                            )
                        else:
                            key = "lost_correct_B0" if field == "lost_B0" else field
                            assert int(value) == counts[key]
            scores = classification(rows, raw["timing"])
            ms = {}
            for k, stat in scores.items():
                for attr, value in raw["scores"][k].items():
                    assert (
                        value == stat["lost_correct_B0" if attr == "lost_B0" else attr]
                    )
                parts = raw["timing"][k]["orders"]
                assert len(parts) == 2
                for order, item in zip(("primary", "reverse"), parts):
                    assert (
                        item["tf32"] == (k == "B1-tf32")
                        and len(item["ns"]) == 15
                        and min(item["ns"]) > 0
                    )
                    assert item["peak_bytes"] >= item["resident_bytes"] > 0
                    v = sorted(item["ns"])[7] / 1e6
                    assert v == item["ms"]
                    check_row(
                        ("ViT-B/16", res["env"]["gpu"], phase, order),
                        k,
                        dict(**stat, ms=v, peak=item["peak_bytes"] / 1048576),
                    )
                samples = sorted(parts[0]["ns"] + parts[1]["ns"])
                ms[k] = (samples[14] + samples[15]) / 2000000
                peak = max(a["peak_bytes"] for a in parts) / 1048576
                assert (
                    ms[k] == raw["timing"][k]["ms"] and peak == raw["timing"][k]["peak"]
                )
                check_row(
                    ("ViT-B/16", res["env"]["gpu"], phase, "pooled"),
                    k,
                    dict(**stat, ms=ms[k], peak=peak),
                )
            for k in ("B0", "F16"):
                for ref in ("B1", "B1-tf32"):
                    speed = speed_table.pop((phase, k, ref))
                    for order in ("primary", "reverse", "pooled"):
                        block = ledger["ViT-B/16", res["env"]["gpu"], phase, order]
                        same(
                            Decimal(speed[order]) * Decimal(block[k]["ms"]),
                            block[ref]["ms"],
                        )
            if phase == "dev":
                assert set(ms) == {"B1", "B1-tf32", "B0", "F16", "R1", "R2"}
                g = res["gates"]
                a = [
                    k
                    for k in ("B0", "F16")
                    if 115 * ms[k] < 100 * min(ms["B1"], ms["B1-tf32"])
                ]
                assert g["A"] == a
                for field in ("flips", "harm"):
                    sol = {k for k in ms if k != "B1" and scores[k][field] == 0}
                    assert set(g["zero_failure"][field]) == sol
                    assert g["B"][field] == ([] if sol else a)
                passes = any(g["B"].values())
                assert g["candidate"] == (min(a, key=ms.get) if passes else None)
                assert ("discovery" in res) == passes
            else:
                assert ("auto" in ms) == (
                    "discovery" in res and "failure" not in res["discovery"]
                )
        assert not split_table and not speed_table
        print(
            len(images),
            "distinct image byte hashes,",
            len(tensors),
            "distinct transformed inputs.",
        )
        cold = res.get("discovery")
        discovery(
            "ViT-B/16",
            res["env"]["gpu"],
            "auto",
            cold["wall_ns"] / 1e9 if cold else None,
            cold["forwards"] if cold else None,
        )
        print(
            "ViT-B/16",
            len(ids),
            "unique indices. Orders, memory, all raw predictions, two gates and archive confirmed.",
        )
    assert len(checked) == sum(map(len, ledger.values()))

    def arithmetic(n, s, b, a):
        delta = Decimal(b) - Decimal(a)
        if delta <= 0:
            assert n == "infinity"
        elif not s:
            assert n == "untimed"
        else:
            assert (int(n) - 1) * delta < Decimal(s) * 1000 <= int(n) * delta, (
                n,
                s,
                b,
                a,
            )

    pay = table(root / "payback.csv")
    seen = set()
    for r in pay:
        e = r["model"], r["device"], r["group"], r["order"]
        k = r["repair"]
        service = r["service"]
        token = e, k, service
        assert token not in seen
        seen.add(token)
        rows = ledger[e]
        admissible = set()
        for name, p in rows.items():
            ok = {
                "exact": int(p["flips"]) == 0,
                "gross": int(p["harm"]) == 0,
                "net": Decimal(p["cost"]) <= Decimal(rows["B1"]["cost"]),
            }[service]
            assert str(ok) == p[service]
            if ok:
                admissible.add(name)
        stock = admissible.intersection(
            {"B0", "F16", "R1", "R2", "R3", "B1", "B1-tf32"}
        )
        assert set(r["acceptable_stock"].split()) == stock
        ranked = sorted((Decimal(rows[n]["ms"]), n) for n in stock if rows[n]["ms"])
        assert (ranked[0][1] if ranked else "") == r["stock"]
        if ranked:
            assert (
                r["stock_ms"] == rows[r["stock"]]["ms"]
                and r["stock_mib"] == rows[r["stock"]]["peak"]
            )
        if k == "absent":
            assert r["N"] == "absent"
            continue
        assert r["repair_ms"] == rows[k]["ms"] and r["repair_mib"] == rows[k]["peak"]
        assert r["discovery_s"] == D.get((e[0], e[1], k), {}).get("seconds", "")
        if k not in admissible:
            assert r["N"] == "inadmissible"
        elif not ranked:
            assert r["N"] == "missing"
        else:
            arithmetic(r["N"], r["discovery_s"], r["stock_ms"], r["repair_ms"])
    for e, rows in ledger.items():
        for k in set(rows).intersection(
            {"auto", "SP", "SP-static", "SP-gated", "SP-capacity"}
        ) or {"absent"}:
            for s in ("exact", "gross", "net"):
                assert (e, k, s) in seen
    windows = table(root / "sensitivity.csv")
    assert len(windows) == 400
    for m in ("G1", "G2"):
        raw = read(wave / "raw" / (m + ".json"))
        for order in ("primary", "reverse"):
            w = [v for v in windows if v["model"] == m and v["order"] == order]
            source = raw["timings" if order == "primary" else "reverse"]
            assert len({(z["stock_window"], z["auto_window"]) for z in w}) == 100
            for r in w:
                for name in ("stock", "auto"):
                    t = source[r["stock"] if name == "stock" else "auto"]["wall"][
                        "samples_ms"
                    ]
                    i = 10 * int(r[name + "_window"])
                    seg = sorted(t[i : i + 10])
                    same(r[name + "_ms"], (seg[4] + seg[5]) / 2)
                assert r["discovery_s"] == D[m, "L4", "auto"]["seconds"]
                arithmetic(r["N"], r["discovery_s"], r["stock_ms"], r["auto_ms"])
            print(
                m,
                order,
                "10x10 timing-window range",
                min(int(r["N"]) for r in w),
                max(int(r["N"]) for r in w),
            )
    rivals = table(root / "comparators.csv")
    for r in rivals:
        a = ledger[r["model"], "L4", "profile", r["order"]]
        assert (
            r["stock_ms"] == a[r["baseline"]]["ms"] and r["auto_ms"] == a["auto"]["ms"]
        )
        assert r["discovery_s"] == D[r["model"], "L4", "auto"]["seconds"]
        arithmetic(r["N"], r["discovery_s"], r["stock_ms"], r["auto_ms"])
    print(
        "Verified",
        len(checked),
        "device-policy records,",
        len(pay),
        "decisions and",
        len(rivals),
        "counterfactuals with adjacent-integer inequalities.",
    )
    print("PASS")


# End independent readback.

if __name__ == "__main__":
    cli()
