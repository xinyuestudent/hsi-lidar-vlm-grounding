#!/usr/bin/env python
"""在 4090 评测实例上计算逐 tile kNN fractions(LOO bank)→ /root/repo1/data/knn_fractions.json"""
import json
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/root/repo1/train")
from grounding_eval import REPO, load_manifest  # noqa: E402
from transformers import AutoImageProcessor, Dinov2Model  # noqa: E402

manifest = load_manifest()
proc = AutoImageProcessor.from_pretrained(
    "/root/autodl-tmp/models/dinov2-base", do_center_crop=False,
    size={"height": 224, "width": 224})
model = Dinov2Model.from_pretrained("/root/autodl-tmp/models/dinov2-base").cuda().eval()
G = 16


def panel(t):
    img = Image.open(f"{REPO}/data/tiles/{t['scene']}").convert("RGB")
    return (img.crop((0, 0, img.width // 3, img.height)),
            np.load(f"{REPO}/data/tiles/{t['ids']}"))


def ids_grid(ids):
    h, w = ids.shape
    ys = np.linspace(0, h, G + 1).astype(int)
    xs = np.linspace(0, w, G + 1).astype(int)
    grid = np.zeros((G, G), dtype=int)
    for i in range(G):
        for j in range(G):
            cell = ids[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            v, c = np.unique(cell[cell > 0], return_counts=True)
            if len(v) and (cell > 0).mean() > 0.5:
                grid[i, j] = v[np.argmax(c)]
    return grid


feats_all, grids_all = [], []
with torch.no_grad():
    for t in manifest:
        img, ids = panel(t)
        px = proc(images=img, return_tensors="pt")["pixel_values"].to("cuda")
        h = model(pixel_values=px).last_hidden_state[:, 1:, :]
        feats_all.append(torch.nn.functional.normalize(h[0], dim=-1).cpu())
        grids_all.append(ids_grid(ids))

out = {}
for i, t in enumerate(manifest):
    bank_f = torch.cat([feats_all[j] for j in range(len(manifest)) if j != i]).cuda()
    bank_l = torch.cat([torch.tensor(grids_all[j].reshape(-1)).cuda()
                        for j in range(len(manifest)) if j != i])
    keep = bank_l > 0
    bank_f, bank_l = bank_f[keep], bank_l[keep]
    f = feats_all[i].cuda()
    sim = f @ bank_f.T
    votes = bank_l[sim.topk(5, dim=1).indices]
    pred = torch.mode(votes, dim=1).values.reshape(G, G).cpu().numpy()
    counts = np.bincount(pred.reshape(-1), minlength=7)[1:]
    total = max(int(counts.sum()), 1)
    out[t["scene"]] = {c: float(v) / total
                       for c, v in enumerate(counts, 1) if v > 0}

with open(f"{REPO}/data/knn_fractions.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print("KNN_FRACTIONS_DONE", len(out))
