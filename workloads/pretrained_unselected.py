"""Pinned, label-scored, unselected pretrained workloads. See pretrained_unselected.md.

Run from the repository root with python -m benchmarks.run_pretrained_unselected.
No hub client, remote code, training, private corpora or conditioned sampling.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn

from benchmarks._checksum import file_sha256

LOCK = "b25fa46512f454ddd4b5cd7a3493ccfe1fb97dc05ccbcd12704d4b59d6de1d7a"
BATCH = 16
WIDTH = {"vision": 256, "sentiment": 128, "autocomplete": 64}
CLASSES = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)
POLICIES = ("B1", "B0", "F16", "R1", "R2", "R3")
GAP = 0.10
HUB = "https://huggingface.co/"
# Auxiliary files use sha256sum order (public content digest, filename).
MODELS = {
    "sentiment": (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "714eb0fa89d2f80546fda750413ed43d93601a13",
        "7c3919835e442510166d267fe7cbe847e0c51cd26d9ba07b89a57b952b49b8aa",
        (
            (
                "582122c8f414793d131e10022ce9ba04e3811a9da6389137ee2f18665b4f4d15",
                "config.json",
            ),
            (
                "5ab9097b4149371c5fd52b2d6e26cb6f9c07c0d19fcfdda895b1adad6b57c3e0",
                "tokenizer_config.json",
            ),
            (
                "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
                "vocab.txt",
            ),
        ),
    ),
    "autocomplete": (
        "distilbert/distilgpt2",
        "2290a62682d06624634c1f46a6ad5be0f47f38aa",
        "e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b",
        (
            (
                "4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a",
                "config.json",
            ),
            (
                "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
                "tokenizer_config.json",
            ),
            (
                "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
                "vocab.json",
            ),
            (
                "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
                "merges.txt",
            ),
            (
                "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
                "tokenizer.json",
            ),
            (
                "b90eadacf585a743a30ea51e8b5c88b8d282a2a34dc0c7e556d0987cdbd68805",
                "generation_config.json",
            ),
        ),
    ),
}
DATA = {
    "vision": (
        (
            "frgfm/imagenette/resolve/7436da8254e74379ed1da50c7baec5f45682772b/"
            "320px/validation-00000-of-00001.parquet"
        ),
        "a1aaa9927c359a5e02cb73666a54fae38347cd70145a67c3c784e4ba0c068cff",
    ),
    "sentiment": (
        (
            "nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/"
            "sst2/validation-00000-of-00001.parquet"
        ),
        "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    ),
    "autocomplete": (
        (
            "EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/"
            "data/lambada_test.jsonl"
        ),
        "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    ),
}


def files(name):
    path, digest = DATA[name]
    yield "data", HUB + "datasets/" + path, digest
    if name == "vision":
        yield (
            "model.pth",
            "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
            "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f",
        )
        return
    repo, revision, sha, extras = MODELS[name]
    base = f"{HUB}{repo}/resolve/{revision}/"
    for digest, filename in extras:
        yield filename, base + filename, digest
    yield "model.safetensors", base + "model.safetensors", sha


def prepare(cache: Path, log: Path, offline=False):
    """Only fixed anonymous URLs. Record local content hashes even on cache hits."""
    if file_sha256(Path(__file__).with_suffix(".md")) != LOCK:
        raise ValueError("Preregistration content mismatch")
    with log.open("x") as records:
        for name in WIDTH:
            folder = cache / name
            folder.mkdir(exist_ok=True, parents=True)
            for filename, url, expected in files(name):
                target = folder / filename
                started = time.perf_counter()
                hit = target.is_file()
                source = target if hit else target.with_suffix(".part")
                if not hit:
                    if offline:
                        raise FileNotFoundError(target)
                    with urlopen(url, timeout=90) as response, source.open("wb") as f:
                        while chunk := response.read(2**20):
                            f.write(chunk)
                digest = file_sha256(source)
                if digest != expected:
                    raise ValueError(f"Checksum mismatch for {url}: {digest}")
                if not hit:
                    source.replace(target)
                row = {
                    "name": name,
                    "url": url,
                    "sha256": digest,
                    "cache_hit": hit,
                    "size": target.stat().st_size,
                    "elapsed_s": time.perf_counter() - started,
                }
                print(json.dumps(row), file=records, flush=True)


def index_rows(name):
    n = WIDTH[name]
    indices = list(range(3925 if name == "vision" else n * 4))
    if name == "vision":
        random.Random(2718).shuffle(indices)
    return indices[: 4 * n]


class Sentiment(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, mask):
        return self.net(input_ids=ids, attention_mask=mask).logits


class Autocomplete(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, mask, positions):
        return self.net(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=1,
        ).logits[:, -1, :]


@dataclass
class Batch:
    split: str
    offset: int
    indices: list[int]
    labels: list[int]
    inputs: tuple[torch.Tensor, ...]
    digests: list[str]


@dataclass
class Workload:
    module: nn.Module
    head: str
    batches: list[Batch]


def prompts(texts, tokenizer):
    contexts, labels = [], []
    for text in texts:
        prefix, last = text.rsplit(" ", 1)
        labels.append(tokenizer.encode(" " + last, add_special_tokens=False)[0])
        contexts.append(tokenizer.encode(prefix, add_special_tokens=False)[-32:])
    ids = torch.tensor([[tokenizer.eos_token_id] * (32 - len(c)) + c for c in contexts])
    mask = torch.tensor([[0] * (32 - len(c)) + [1] * len(c) for c in contexts])
    return (ids, mask, (mask.cumsum(1) - 1).clamp_min(0)), labels


def load(name: str, cache: Path, device: str) -> Workload:
    """Materialize identical requests, in split order. Never read model outcomes here."""
    folder = cache / name
    rows = index_rows(name)
    if name == "vision":
        import pyarrow.parquet as pq
        from PIL import Image
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        transform = weights.transforms()
        module = mobilenet_v3_small(weights=None)
        module.load_state_dict(
            torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        )
        head = "classifier.3"
        table = pq.read_table(folder / "data", use_threads=False)
        if len(table) != 3925:
            raise ValueError("Wrong vision validation split")

        def examples(ix):
            images = []
            for i in ix:
                with Image.open(
                    io.BytesIO(table["image"][i].as_py()["bytes"])
                ) as image:
                    images.append(transform(image.convert("RGB")))
            return (torch.stack(images),), [
                CLASSES[table["label"][i].as_py()] for i in ix
            ]
    else:
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, use_fast=True
        )
        kwargs = {
            "local_files_only": True,
            "attn_implementation": "eager",
            "use_safetensors": True,
        }
        if name == "sentiment":
            import pyarrow.parquet as pq

            module = Sentiment(
                AutoModelForSequenceClassification.from_pretrained(folder, **kwargs)
            )
            head = "net.classifier"
            table = pq.read_table(folder / "data", use_threads=False)

            def examples(ix):
                batch = tokenizer(
                    [table["sentence"][i].as_py() for i in ix],
                    truncation=True,
                    padding="max_length",
                    max_length=32,
                    return_tensors="pt",
                )
                return (batch.input_ids, batch.attention_mask), [
                    table["label"][i].as_py() for i in ix
                ]
        else:
            module = Autocomplete(
                AutoModelForCausalLM.from_pretrained(folder, **kwargs)
            )
            head = "net.lm_head"
            with (folder / "data").open() as f:
                stories = [json.loads(line)["text"] for line in f]

            def examples(ix):
                return prompts([stories[i] for i in ix], tokenizer)

    batches = []
    for offset in range(0, len(rows), BATCH):
        indices = rows[offset : offset + BATCH]
        args, labels = examples(indices)
        digests = [
            hashlib.sha256(
                b"".join(item.numpy().tobytes() for item in example)
            ).hexdigest()
            for example in zip(*args)
        ]
        batches.append(
            Batch(
                f"S{offset // WIDTH[name] + 1}",
                offset,
                indices,
                labels,
                tuple(x.to(device) for x in args),
                digests,
            )
        )
    return Workload(module.eval().float().to(device), head, batches)


class FullHead(nn.Module):
    """Original FP32 weights, including tied weights. No second AMP head evaluation."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        with torch.amp.autocast(x.device.type, enabled=False):
            return self.head(x.float())


class Ordinary:
    """Stock AMP plus linear-head and request-level engineering alternatives."""

    def __init__(self, workload, policy):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.model = workload.module
        self.path = workload.head
        self.head = self.model.get_submodule(self.path)
        self.policy = policy
        self.saved = None

    def _remember(self, module, args):
        self.saved = args[0]

    def __enter__(self):
        if self.policy == "R1":
            self.model.set_submodule(self.path, FullHead(self.head).eval())
        elif self.policy == "R2":
            self.hook = self.head.register_forward_pre_hook(self._remember)
        return self

    def __exit__(self, *_):
        if self.policy == "R1":
            self.model.set_submodule(self.path, self.head)
        elif self.policy == "R2":
            self.hook.remove()
            self.saved = None

    def __call__(self, *args):
        """Return logits and row indices replayed. Run under no_grad, outside autocast."""
        policy = self.policy
        if policy == "B1":
            return self.model(*args), None
        dtype = torch.float16 if policy == "F16" else torch.bfloat16
        with torch.amp.autocast(args[0].device.type, dtype=dtype):
            scores = self.model(*args)
        if policy not in ("R2", "R3"):
            return scores, None
        scores = scores.float()
        best = scores.topk(2).values
        rows = torch.where(best[:, 0] - best[:, 1] <= GAP)[0]
        if rows.numel():
            if policy == "R2":
                # One projection per request row. GPT-2 uses [B, 1, hidden].
                activation = self.saved.index_select(0, rows).float()
                replay = nn.functional.linear(
                    activation, self.head.weight, self.head.bias
                )
                replay = replay.reshape(rows.numel(), scores.size(1))
            else:
                replay = self.model(*(x.index_select(0, rows) for x in args))
            scores = scores.index_copy(0, rows, replay)
        self.saved = None
        return scores, rows
