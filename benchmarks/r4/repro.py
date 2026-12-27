"""Two unit centers, one item per bucket. The bucket decides the item."""
import torch
from torch.nn import functional as F


def route(x):
    identity = torch.eye(2)
    query = F.normalize(F.linear(x, identity), dim=-1)
    return F.linear(query, identity)


if __name__ == "__main__":
    x = torch.tensor([[1., 1.001], [0., 1.]])  # close call and clear winner
    ref = route(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low = route(x)
        fixed = low.float()
        close = (fixed[:, 0] - fixed[:, 1]).abs() <= 2 * torch.finfo(low.dtype).eps
        with torch.autocast("cpu", enabled=False):
            fixed[close] = route(x[close])

    for name, scores in [("FP32", ref), ("BF16", low), ("repaired", fixed)]:
        print(name, scores.tolist(), "buckets", scores.argmax(-1).tolist())
    assert low.argmax(-1).tolist() == [0, 1]
    assert ref.argmax(-1).tolist() == fixed.argmax(-1).tolist() == [1, 1]
