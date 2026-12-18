"""Tiny traffic-light detector used by the local pilot."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

KEYS = "R_circle Y_circle G_circle R_left Y_left G_left R_right Y_right G_right".split()
ROI = (320, 0, 960, 360)
SHAPE = (320, 160)
SX, SY = 8, 9  # one stride-4 output cell corresponds to 8x9 source pixels


def conv(a, b, k, st=1, d=1, g=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, st, k // 2 * d, dilation=d, groups=g, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class Net(nn.Sequential):
    def __init__(self):
        super().__init__(
            conv(3, 8, 3, 2),
            conv(8, 8, 3, 2, g=8),
            conv(8, 12, 1),
            conv(12, 12, 3, g=12),
            conv(12, 16, 1),
            conv(16, 16, 3, d=2, g=16),
            conv(16, 16, 1),
            conv(16, 16, 3, d=3, g=16),
            conv(16, 16, 1),
            nn.Conv2d(16, 14, 1),
        )
        with torch.no_grad():
            self[-1].bias[0] = -2


def load(row):
    with Image.open(row["image"]) as im:
        assert im.size == (1280, 720)
        arr = np.array(im.convert("RGB").crop(ROI).resize(SHAPE, Image.Resampling.BILINEAR))
    x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255
    t = torch.full((14, 40, 80), -1.0)
    positives = {}
    clipped = 0
    for b in row["boxes"]:
        x0, y0, x1, y1 = b["xyxy"]
        if x0 < 320 or y0 < 0 or x1 > 960 or y1 > 360:
            clipped += 1
            continue
        assert x0 < x1 and y0 < y1 and len(b["labels"]) == 9 and set(b["labels"]) <= {-1, 0, 1}
        u, v = ((x0 + x1) / 2 - 320) / SX, (y0 + y1) / 2 / SY
        j, i = int(v), int(u)
        assert (j, i) not in positives
        positives[j, i] = b
        t[:, j, i] = torch.tensor(
            [1, u - i, v - j, math.log((x1 - x0) / SX), math.log((y1 - y0) / SY), *b["labels"]]
        )
    # Non-center grids whose center falls inside the same annotated housing.
    # This supervises only the location of a center, not empty background.
    for b in positives.values():
        x0, y0, x1, y1 = b["xyxy"]
        for j in range(max(0, y0 // SY), min(40, y1 // SY + 1)):
            for i in range(max(0, (x0 - 320) // SX), min(80, (x1 - 320) // SX + 1)):
                if (
                    (j, i) not in positives
                    and x0 <= 320 + (i + 0.5) * SX < x1
                    and y0 <= (j + 0.5) * SY < y1
                ):
                    t[0, j, i] = 0
    return x, t, positives, clipped


def loss(p, t):
    q = p.permute(0, 2, 3, 1)
    g = t.permute(0, 2, 3, 1)
    pos = g[..., 0] == 1
    neg = g[..., 0] == 0

    def binary(v, y):
        return F.binary_cross_entropy_with_logits(v, y) if v.numel() else v.sum()

    pobj = binary(q[..., 0][pos], g[..., 0][pos])
    nobj = binary(q[..., 0][neg], g[..., 0][neg])
    zp = q[pos]
    zg = g[pos]
    boxes = F.smooth_l1_loss(torch.cat([zp[:, 1:3].sigmoid(), zp[:, 3:5]], axis=-1), zg[:, 1:5])
    a, b = zp[:, 5:], zg[:, 5:]
    known = b >= 0
    lamp = binary(a[known], b[known])
    return pobj + nobj + 2 * boxes + lamp, [float(n.detach()) for n in (pobj, nobj, boxes, lamp)]


def decode(q, i, j):
    x = (i + float(q[1].sigmoid())) * SX + 320
    y = (j + float(q[2].sigmoid())) * SY
    w = math.exp(float(q[3].clamp(-5, 5))) * SX
    h = math.exp(float(q[4].clamp(-5, 5))) * SY
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def lamp(q, b):
    return [
        None if label == -1 else {"truth": label, "p": round(float(p), 5)}
        for label, p in zip(b["labels"], q[5:].sigmoid())
    ]


def tally(rows, key):
    out = {}
    for k, cls in enumerate(KEYS):
        a = [
            item[k] for item in (r[key] for r in rows) if item is not None and item[k] is not None
        ]
        out[cls] = {
            "positive_count": sum(x["truth"] for x in a),
            "negative_count": sum(1 - x["truth"] for x in a),
            "positive_detected_at_0.5": sum(x["truth"] == 1 and x["p"] >= 0.5 for x in a),
            "negative_correct_at_0.5": sum(x["truth"] == 0 and x["p"] < 0.5 for x in a),
        }
    return out


@torch.no_grad()
def assess(net, samples):
    net.eval()
    out = []
    for x, t, boxes, n, row in samples:
        p = net(x[None].to(next(net.parameters()).device))[0]
        obj = p[0].sigmoid()
        # Local maxima; fixed top 5, object threshold >=0.5 and greedy one-to-one IoU >=0.5.
        keep = (obj >= 0.5) & (obj == F.max_pool2d(obj[None, None], 3, stride=1, padding=1)[0, 0])
        chosen = sorted(
            [(float(obj[j, i]), int(j), int(i)) for j, i in keep.nonzero()], reverse=True
        )[:5]
        guesses = [(s, j, i, decode(p[:, j, i], i, j)) for s, j, i in chosen]
        pairs = sorted(
            [
                (iou(b["xyxy"], bb), g, j, i)
                for g, (_, _, _, bb) in enumerate(guesses)
                for (j, i), b in boxes.items()
            ],
            reverse=True,
        )
        assigned = {}
        taken = set()
        for u, g, j, i in pairs:
            if u >= 0.5 and (j, i) not in assigned and g not in taken:
                assigned[j, i] = g
                taken.add(g)
        for (j, i), b in boxes.items():
            q = p[:, j, i]
            gt_box = decode(q, i, j)
            g = assigned.get((j, i))
            match = None if g is None else guesses[g]
            best = max([iou(bb, b["xyxy"]) for _, _, _, bb in guesses], default=0)
            out.append(
                dict(
                    clip=row["clip"],
                    image=Path(row["image"]).name,
                    truth_box_xyxy=b["xyxy"],
                    gt_cell_decoded_xyxy=gt_box,
                    gt_cell_iou=iou(gt_box, b["xyxy"]),
                    gt_cell_lamp=lamp(q, b),
                    gt_cell_objectness=float(q[0].sigmoid()),
                    best_iou_at_detector_threshold=best,
                    detector_candidates=len(guesses),
                    matched_iou=None if match is None else iou(match[3], b["xyxy"]),
                    matched_lamp=None if match is None else lamp(p[:, match[1], match[2]], b),
                )
            )
    return {
        "rows": out,
        "GT_anchor_lamps": tally(out, "gt_cell_lamp"),
        "matched_lamps": tally(out, "matched_lamp"),
        "matched": sum(r["matched_iou"] is not None for r in out),
        "GT_count": len(out),
        "avg_GT_anchor_iou": sum(r["gt_cell_iou"] for r in out) / max(1, len(out)),
    }


def check():
    p = torch.zeros((1, 14, 40, 80), requires_grad=True)
    t = torch.full_like(p, -1)
    t[0, :5, 12, 30] = torch.tensor([1, 0.5, 0.5, 1.2, 0.0])
    t[0, 5, 12, 30] = 1
    t[0, 6, 12, 30] = 0
    t[0, 0, 12, 31] = 0
    value, _ = loss(p, t)
    value.backward()
    assert p.grad[0, 7:, 12, 30].abs().sum() == 0 and p.grad[0, :, 0, 0].abs().sum() == 0
    assert p.grad[0, 5, 12, 30] < 0 and p.grad[0, 6, 12, 30] > 0
    assert p.grad[0, 0, 12, 30] < 0 and p.grad[0, 0, 12, 31] > 0
    assert Net()(torch.ones(1, 3, 160, 320)).shape == (1, 14, 40, 80)
