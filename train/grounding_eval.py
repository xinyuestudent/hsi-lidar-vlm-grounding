#!/usr/bin/env python
"""Grounding 注入实验:DINOv2 kNN 分类图作为第 4 面板喂给 VLM,治"主导类 9.1%"短板。

流程:
  1) DINOv2 提取全部 22 tiles 的 patch 特征(每 tile 一次前向)
  2) 两种 bank 模式生成 kNN 分类图(调色板与 GT cls 图一致,NEAREST 放大到 tile 尺寸):
       strict: bank=19 train tiles → 只预测 3 val tiles(零泄漏)
       loo   : 每 tile bank=其余 21 tiles → 全量 22 张(有 50% 重叠泄漏,如实标注)
  3) 合成四联图(假彩色|PCA|高度|kNN分类图)→ Qwen-VL prompt v3(带颜色-类别对照)
  4) 与 v0.1 相同的 JSON 逐类判定 + 自动判分

用法: python grounding_eval.py [--modes strict,loo] [--max-new 192]
输出: /root/repo1/data/grounding_results.json
"""
import argparse
import json
import os
import re
import time

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image

REPO = "/root/repo1"
CLASSES = {1: ["苹果园", "apple orchard"], 2: ["建筑物", "building"],
           3: ["裸地", "ground"], 4: ["林地", "wood", "forest"],
           5: ["葡萄园", "vineyard"], 6: ["道路", "road", "roads"]}
PALETTE = np.array(
    [[0, 0, 0], [200, 60, 60], [60, 120, 220], [240, 200, 60],
     [80, 170, 80], [150, 90, 170], [130, 130, 130], [230, 140, 90],
     [60, 200, 200], [180, 220, 120], [30, 70, 140], [250, 250, 250]], dtype=np.uint8)
PROMPT_V3 = (
    "这是一张遥感四联场景图:1=高光谱假彩色,2=主成分分析(PCA),3=LiDAR高度图,"
    "4=地物分类预测图(由图像patch最近邻投票生成,可能含噪声)。\n"
    "预测图颜色对应:红=苹果园,蓝=建筑物,黄=裸地,绿=林地,紫=葡萄园,灰=道路。\n"
    "请综合四张图,逐类判断6类地物是否可见,并给出面积占比最大的类。"
    "注意:图中通常只有1-3类可见,不要多列。\n"
    '只输出JSON,不要任何其他文字:\n'
    '{"苹果园": true或false, "建筑物": true或false, "裸地": true或false, '
    '"林地": true或false, "葡萄园": true或false, "道路": true或false, '
    '"dominant": "占比最大的类别名", "dominant_fraction_pct": 数字}'
)

PROMPT_STATS = (
    "这是一张遥感三联场景图:1=高光谱假彩色,2=主成分分析(PCA),3=LiDAR高度图。\n"
    "此外给出该区域的密集特征kNN分类预测图的类别像素占比统计(可能有噪声):\n"
    "{stats}\n"
    "请综合三张图与上述统计,逐类判断6类地物是否可见,并给出面积占比最大的类。"
    "注意:图中通常只有1-3类可见,不要多列。\n"
    '只输出JSON,不要任何其他文字:\n'
    '{"苹果园": true或false, "建筑物": true或false, "裸地": true或false, '
    '"林地": true或false, "葡萄园": true或false, "道路": true或false, '
    '"dominant": "占比最大的类别名", "dominant_fraction_pct": 数字}'
)


# ---------------- 通用工具(与 zero_shot_eval 同口径) ----------------
def load_manifest():
    with open(f"{REPO}/data/tiles/manifest.json", encoding="utf-8") as f:
        return json.load(f)


def gt_stats(t):
    ids = np.load(f"{REPO}/data/tiles/{t['ids']}")
    vals, counts = np.unique(ids[ids > 0], return_counts=True)
    frac = {int(v): float(c) for v, c in zip(vals, counts / counts.sum())}
    return frac, max(frac, key=frac.get)


def match_classes(text):
    found = []
    for cid, names in CLASSES.items():
        for n in names:
            if re.match(r"^[a-z ]+$", n):
                if re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE):
                    found.append(cid)
                    break
            elif n in text:
                found.append(cid)
                break
    return sorted(set(found))


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def row_from_pred(t, frac, gt_dom, pred_set, pred_dom, pred_pct, obj, answer):
    inter = len(set(pred_set) & set(frac))
    p = inter / len(pred_set) if pred_set else 0.0
    r = inter / len(frac) if frac else 0.0
    gt_pct = frac[gt_dom] * 100
    abs_err = abs(pred_pct - gt_pct) if pred_pct is not None else 100.0
    cls_correct = sum(1 for c in CLASSES if (c in pred_set) == (c in frac)) / len(CLASSES)
    return {"tile": t["scene"], "gt_set": sorted(frac), "gt_dom": gt_dom,
            "gt_pct": round(gt_pct, 1), "pred_set": sorted(pred_set),
            "pred_dom": pred_dom, "pred_pct": pred_pct,
            "set_p": round(p, 3), "set_r": round(r, 3),
            "set_f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "cls_acc": round(cls_correct, 3), "dom_ok": pred_dom == gt_dom,
            "pct_abs_err": round(abs_err, 1),
            "pct_within_10": bool(abs_err <= 10), "json_ok": obj is not None,
            "raw": answer[:250]}


def aggregate(rows):
    n = len(rows)
    return {"n": n,
            "set_precision": round(float(np.mean([r["set_p"] for r in rows])), 3),
            "set_recall": round(float(np.mean([r["set_r"] for r in rows])), 3),
            "set_f1_macro": round(float(np.mean([r["set_f1"] for r in rows])), 3),
            "cls_acc_macro": round(float(np.mean([r["cls_acc"] for r in rows])), 3),
            "dominant_acc": round(float(np.mean([r["dom_ok"] for r in rows])), 3),
            "pct_abs_err_mean": round(float(np.mean([r["pct_abs_err"] for r in rows])), 1),
            "pct_within_10_rate": round(float(np.mean([r["pct_within_10"] for r in rows])), 3),
            "json_parse_rate": round(float(np.mean([r["json_ok"] for r in rows])), 3)}


# ---------------- DINOv2 kNN 特征与预测图 ----------------
def build_features(manifest, model_path):
    from transformers import AutoImageProcessor, Dinov2Model
    proc = AutoImageProcessor.from_pretrained(
        model_path, do_center_crop=False, size={"height": 224, "width": 224})
    model = Dinov2Model.from_pretrained(model_path).cuda().eval()
    G = 224 // 14

    def panel(t):
        img = Image.open(f"{REPO}/data/tiles/{t['scene']}").convert("RGB")
        return img.crop((0, 0, img.width // 3, img.height)), \
            np.load(f"{REPO}/data/tiles/{t['ids']}")

    @torch.no_grad()
    def feats(img):
        px = proc(images=img, return_tensors="pt")["pixel_values"].to("cuda")
        h = model(pixel_values=px).last_hidden_state[:, 1:, :]
        return torch.nn.functional.normalize(h[0], dim=-1)  # (256,768)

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
    for t in manifest:
        img, ids = panel(t)
        feats_all.append(feats(img).cpu())
        grids_all.append(ids_grid(ids))
    return feats_all, grids_all


def knn_predict(fi, feats_all, grids_all, bank_idx, k=5):
    """tile i 的每-patch kNN 投票 → (16,16) 类别网格。"""
    f = feats_all[fi].cuda()                                   # (256,768)
    bank_f = torch.cat([feats_all[j] for j in bank_idx]).cuda()
    bank_l = torch.cat([torch.tensor(grids_all[j].reshape(-1)).cuda()
                        for j in bank_idx])
    keep = bank_l > 0
    bank_f, bank_l = bank_f[keep], bank_l[keep]
    sim = f @ bank_f.T                                         # (256,N)
    votes = bank_l[sim.topk(k, dim=1).indices]                 # (256,k)
    pred = torch.mode(votes, dim=1).values
    return pred.reshape(grids_all[fi].shape).cpu().numpy()


def make_grounded_image(t, knn_grid, out_path):
    """三联图 + kNN 分类图(NEAREST 放大到面板尺寸)→ 四联 PNG。"""
    tri = Image.open(f"{REPO}/data/tiles/{t['scene']}").convert("RGB")
    pw, ph = tri.width // 3, tri.height
    m = Image.fromarray(PALETTE[np.clip(knn_grid, 0, len(PALETTE) - 1)])
    m = m.resize((pw, ph), Image.NEAREST)
    canvas = Image.new("RGB", (tri.width + pw, ph))
    canvas.paste(tri, (0, 0))
    canvas.paste(m, (tri.width, 0))
    canvas.save(out_path)


# ---------------- VLM 阶段 ----------------
def vlm_eval(manifest, stats_by_tile, model_path):
    """stats_by_tile: {scene: {class_id: fraction}} — kNN 统计作为文本证据。"""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        model_path, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa")

    rows = []
    for i, t in enumerate(manifest):
        frac, gt_dom = gt_stats(t)
        img = f"{REPO}/data/tiles/{t['scene']}"
        knn_frac = stats_by_tile[t["scene"]]
        s = "、".join(f"{CLASSES[c][0]}{int(round(v*100))}%"
                      for c, v in sorted(knn_frac.items(), key=lambda kv: -kv[1]))
        prompt = PROMPT_STATS.replace("{stats}", s)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": f"file://{img}"},
            {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        imgs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=imgs, padding=True,
                           return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        answer = processor.batch_decode(
            out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

        obj = extract_json(answer)
        if obj is None:
            pred_set, pred_dom, pred_pct = match_classes(answer), None, None
        else:
            per = {}
            for cid, names in CLASSES.items():
                if names[0] in obj:
                    per[cid] = bool(obj[names[0]])
            pred_set = sorted(c for c, v in per.items() if v) if per \
                else match_classes(json.dumps(obj, ensure_ascii=False))
            m = match_classes(str(obj.get("dominant", "")))
            pred_dom = m[0] if m else None
            try:
                pred_pct = float(obj.get("dominant_fraction_pct"))
            except (TypeError, ValueError):
                pred_pct = None
        rows.append(row_from_pred(t, frac, gt_dom, pred_set, pred_dom,
                                  pred_pct, obj, answer))
        print(f"[vlm {i+1}/{len(manifest)}] dom_ok={rows[-1]['dom_ok']} "
              f"f1={rows[-1]['set_f1']} raw={answer[:60]!r}", flush=True)
    return rows


def knn_only_eval(manifest_idx, feats_all, grids_all, bank_of, manifest):
    """kNN 自己(不过 VLM)在指定 tiles 上的四指标。"""
    rows = []
    for fi in manifest_idx:
        t = manifest[fi]
        frac, gt_dom = gt_stats(t)
        grid = knn_predict(fi, feats_all, grids_all, bank_of[fi])
        counts = np.bincount(grid.reshape(-1), minlength=7)[1:]
        fr = {c: float(v) / max(counts.sum(), 1) for c, v in enumerate(counts, 1) if v > 0}
        pred_set = [c for c in CLASSES if fr.get(c, 0) > 0.02] or [max(fr, key=fr.get)]
        pred_dom = max(fr, key=fr.get)
        rows.append(row_from_pred(t, frac, gt_dom, pred_set, pred_dom,
                                  fr.get(pred_dom, 0) * 100, {"k": 1}, "knn"))
    return rows, aggregate(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="strict,loo")
    ap.add_argument("--dinov2-path", default="/root/autodl-tmp/models/dinov2-base")
    ap.add_argument("--vlm-path", default="/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")
    args = ap.parse_args()
    modes = args.modes.split(",")

    manifest = load_manifest()
    n_val = max(1, int(len(manifest) * 0.15))
    val_idx, train_idx = list(range(n_val)), list(range(n_val, len(manifest)))
    t0 = time.time()

    feats_all, grids_all = build_features(manifest, args.dinov2_path)
    print(f"[grounding] features done: {len(manifest)} tiles "
          f"({time.time()-t0:.0f}s)", flush=True)

    out_path = f"{REPO}/data/grounding_results.json"
    results = {}
    if os.path.exists(out_path):  # 保留上一轮 vlm_map 结果
        with open(out_path, encoding="utf-8") as f:
            results = json.load(f)

    for mode in modes:
        if mode == "strict":
            targets = [(i, train_idx) for i in val_idx]       # bank=train only
        else:                                                  # loo
            targets = [(i, [j for j in range(len(manifest)) if j != i])
                       for i in range(len(manifest))]
        tile_idx = [fi for fi, _ in targets]
        bank_of = dict(targets)

        knn_frac = {}
        for fi, bank in targets:
            grid = knn_predict(fi, feats_all, grids_all, bank)
            counts = np.bincount(grid.reshape(-1), minlength=7)[1:]
            knn_frac[manifest[fi]["scene"]] = {
                c: float(v) / max(int(counts.sum()), 1)
                for c, v in enumerate(counts, 1) if v > 0}

        r, s = knn_only_eval(tile_idx, feats_all, grids_all, bank_of, manifest)
        results[f"knn_only_{mode}"] = {"summary": s, "rows": r}
        print(f"[grounding] knn_only_{mode}:", json.dumps(s, ensure_ascii=False),
              flush=True)

        rows = vlm_eval([manifest[fi] for fi in tile_idx], knn_frac, args.vlm_path)
        results[f"vlm_stats_{mode}"] = {"summary": aggregate(rows), "rows": rows}
        print(f"[grounding] vlm_stats_{mode}:", json.dumps(
            results[f"vlm_stats_{mode}"]["summary"], ensure_ascii=False), flush=True)

    results["seconds"] = round(time.time() - t0, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("[grounding] saved -> data/grounding_results.json")


if __name__ == "__main__":
    main()
