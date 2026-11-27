#!/usr/bin/env python
"""骨干对比实验:CLIP 零样本 / DINOv2+kNN 探针,与 zero_shot_eval.py 同一套 22-tile 评测集与四指标。

方法定位(README 对比表用):
  CLIP zero-shot : 输入=整张三联图(与 VLM 同输入);零训练;presence=softmax>0.15;dominant=argmax;pct=softmax 概率
  DINOv2+kNN     : 输入=左假彩色面板;参考库=train tiles 的 patch 特征(无梯度训练);
                   val tile 的每个 patch 余弦 5-NN 投票 → 像素级类别 → 聚合成 tile 指标
  (仅评 val tiles: stride=48<tile=96 相邻 tile 有 50% 重叠,全量 LOO 会泄漏)

用法: python probe_eval.py [--backbone both] [--clip-path ...] [--dinov2-path ...]
输出: /root/repo1/data/probe_results.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image

REPO = "/root/repo1"
CLASSES = {1: "apple orchard", 2: "buildings", 3: "bare ground",
           4: "forest / wood", 5: "vineyard", 6: "roads"}
PROMPTS = {c: f"an aerial photo of {n}" for c, n in CLASSES.items()}
PRESENCE_THRESH_CLIP = 0.15   # 6 类近均匀 1/6≈0.167 之下视为弱证据
KNN_K = 5
PRESENCE_FRAC_DINO = 0.02     # patch 投票占比 >2% 视为可见


def load_split():
    with open(f"{REPO}/data/tiles/manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    n_val = max(1, int(len(manifest) * 0.15))
    return manifest[:n_val], manifest[n_val:]


def gt_stats(t):
    ids = np.load(f"{REPO}/data/tiles/{t['ids']}")
    vals, counts = np.unique(ids[ids > 0], return_counts=True)
    frac = {int(v): float(c) for v, c in zip(vals, counts / counts.sum())}
    return frac, max(frac, key=frac.get)


def aggregate_metrics(rows):
    n = len(rows)
    return {
        "n": n,
        "set_precision": round(float(np.mean([r["set_p"] for r in rows])), 3),
        "set_recall": round(float(np.mean([r["set_r"] for r in rows])), 3),
        "set_f1_macro": round(float(np.mean([r["set_f1"] for r in rows])), 3),
        "cls_acc_macro": round(float(np.mean([r["cls_acc"] for r in rows])), 3),
        "dominant_acc": round(float(np.mean([r["dom_ok"] for r in rows])), 3),
        "pct_abs_err_mean": round(float(np.mean([r["pct_abs_err"] for r in rows])), 1),
        "pct_within_10_rate": round(float(np.mean([r["pct_within_10"] for r in rows])), 3),
    }


def row_from_pred(t, frac, gt_dom, pred_set, pred_dom, pred_pct):
    inter = len(set(pred_set) & set(frac))
    p = inter / len(pred_set) if pred_set else 0.0
    r = inter / len(frac) if frac else 0.0
    gt_pct = frac[gt_dom] * 100
    abs_err = abs(pred_pct - gt_pct) if pred_pct is not None else 100.0
    cls_correct = sum(1 for c in CLASSES if (c in pred_set) == (c in frac)) / len(CLASSES)
    return {"tile": t["scene"], "gt_set": sorted(frac), "gt_dom": gt_dom,
            "pred_set": sorted(pred_set), "pred_dom": pred_dom, "pred_pct": pred_pct,
            "set_p": round(p, 3), "set_r": round(r, 3),
            "set_f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "cls_acc": round(cls_correct, 3), "dom_ok": pred_dom == gt_dom,
            "pct_abs_err": round(abs_err, 1),
            "pct_within_10": bool(abs_err <= 10)}


# ---------------------------------------------------------------- CLIP
def _text_embed(model, tinputs):
    """text_model → EOS pooler → projection(避开 v5 全模型 forward 的 pixel_values 必填)。"""
    out = model.text_model(input_ids=tinputs["input_ids"],
                           attention_mask=tinputs.get("attention_mask"))
    return torch.nn.functional.normalize(model.text_projection(out.pooler_output), dim=-1)


def _image_embed(model, iinputs):
    out = model.vision_model(pixel_values=iinputs["pixel_values"])
    return torch.nn.functional.normalize(model.visual_projection(out.pooler_output), dim=-1)


def run_clip(manifest, model_path):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_path, torch_dtype=torch.float32).cuda().eval()
    proc = CLIPProcessor.from_pretrained(model_path)
    scale = float(model.logit_scale.exp()) if hasattr(model, "logit_scale") else 100.0

    with torch.no_grad():
        tinputs = proc(text=[PROMPTS[c] for c in CLASSES], return_tensors="pt",
                       padding=True, truncation=True).to("cuda")
        tfeat = _text_embed(model, tinputs)

    rows = []
    for t in manifest:
        frac, gt_dom = gt_stats(t)
        img = Image.open(f"{REPO}/data/tiles/{t['scene']}").convert("RGB")
        with torch.no_grad():
            iinputs = proc(images=img, return_tensors="pt").to("cuda")
            ifeat = _image_embed(model, iinputs)
            probs = (ifeat @ tfeat.T * scale).softmax(dim=-1)[0].tolist()
        pred_set = [c for c, ci in zip(CLASSES, range(6)) if probs[ci] > PRESENCE_THRESH_CLIP]
        if not pred_set:
            pred_set = [list(CLASSES)[int(np.argmax(probs))]]
        dom = list(CLASSES)[int(np.argmax(probs))]
        rows.append(row_from_pred(t, frac, gt_dom, pred_set, dom, probs[int(np.argmax(probs))] * 100))
    return rows, aggregate_metrics(rows)


# ---------------------------------------------------------------- DINOv2 + kNN
def panel_and_ids(t):
    """取三联图左面板(假彩色)+ 类别 ids。"""
    img = Image.open(f"{REPO}/data/tiles/{t['scene']}").convert("RGB")
    w = img.width // 3
    return img.crop((0, 0, w, img.height)), np.load(f"{REPO}/data/tiles/{t['ids']}")


def run_dinov2(train, val, model_path):
    import torch
    from transformers import AutoImageProcessor, Dinov2Model

    proc = AutoImageProcessor.from_pretrained(
        model_path, do_center_crop=False, size={"height": 224, "width": 224})
    model = Dinov2Model.from_pretrained(model_path).cuda().eval()
    P = 14
    G = 224 // P  # 16×16 patch 网格

    @torch.no_grad()
    def patch_feats(img):
        px = proc(images=img, return_tensors="pt")["pixel_values"].to("cuda")
        out = model(pixel_values=px).last_hidden_state[:, 1:, :]  # 去 CLS
        return torch.nn.functional.normalize(out[0], dim=-1)      # (256, 768)

    def ids_grid(ids):
        """ids 原尺寸 → 16×16 网格众数类(跳过含大量背景的格)。"""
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

    # 参考库(train tiles 的有标注 patch)
    bank_f, bank_l = [], []
    for t in train:
        img, ids = panel_and_ids(t)
        grid = ids_grid(ids)
        f = patch_feats(img).cpu().numpy()
        for i in range(G):
            for j in range(G):
                if grid[i, j] > 0:
                    bank_f.append(f[i * G + j])
                    bank_l.append(int(grid[i, j]))
    bank_f = torch.tensor(np.stack(bank_f)).cuda()
    bank_l = torch.tensor(bank_l).cuda()
    print(f"[dinov2] bank: {len(bank_l)} patches from {len(train)} train tiles")

    rows = []
    for t in val:
        frac, gt_dom = gt_stats(t)
        img, _ = panel_and_ids(t)
        f = patch_feats(img)                                   # (256,768)
        sim = f @ bank_f.T                                     # (256,N)
        topk = sim.topk(KNN_K, dim=1).indices                  # (256,k)
        votes = bank_l[topk]                                   # (256,k)
        pred_patch = torch.mode(votes, dim=1).values           # 每 patch 众数类
        counts = torch.bincount(pred_patch, minlength=7).float()[1:]  # 1..6
        fracs = (counts / counts.sum()).tolist()
        pred_set = [c for c in CLASSES if fracs[c - 1] > PRESENCE_FRAC_DINO]
        if not pred_set:
            pred_set = [int(np.argmax(fracs)) + 1]
        dom = int(np.argmax(fracs)) + 1
        rows.append(row_from_pred(t, frac, gt_dom, pred_set, dom, max(fracs) * 100))
    return rows, aggregate_metrics(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="both", choices=["clip", "dinov2", "both"])
    ap.add_argument("--clip-path", default="/root/autodl-tmp/models/clip-vit-large-patch14")
    ap.add_argument("--dinov2-path", default="/root/autodl-tmp/models/dinov2-base")
    args = ap.parse_args()

    val, train = load_split()
    print(f"[probe] val={len(val)} train={len(train)}")
    results, t0 = {}, time.time()

    if args.backbone in ("clip", "both"):
        rows, summary = run_clip(val + train, args.clip_path)
        results["clip_zeroshot"] = {"summary": summary, "rows": rows}
        print("[probe] CLIP:", json.dumps(summary))
    if args.backbone in ("dinov2", "both"):
        rows, summary = run_dinov2(train, val, args.dinov2_path)
        results["dinov2_knn"] = {"summary": summary, "rows": rows}
        print("[probe] DINOv2:", json.dumps(summary))

    results["seconds"] = round(time.time() - t0, 1)
    with open(f"{REPO}/data/probe_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("[probe] saved -> data/probe_results.json")


if __name__ == "__main__":
    main()
