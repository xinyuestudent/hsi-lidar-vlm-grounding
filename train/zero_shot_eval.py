#!/usr/bin/env python
"""repo① v0 零样本评测:Qwen2.5-VL 读 Trento 三联 tile → JSON 结构化回答 → 自动判分。

判分维度(无训练、纯推理):
  1. 类别集合 F1:回答的 classes_present vs GT(ids/*.npy 的 unique>0)
  2. 主导类准确率:dominant vs GT 像素占比 argmax
  3. 占比误差:dominant_fraction_pct vs GT 占比(绝对误差 / ±10pct 命中率)
  4. JSON 解析成功率(prompt 只要求 JSON;解析失败本身是指标 —— 印证"约束解码"的必要性)

用法(云端): python zero_shot_eval.py [--limit 2] [--model /root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct]
输出: /root/repo1/data/eval_results.json
"""
import argparse
import json
import os
import re
import time

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")

import numpy as np

REPO = "/root/repo1"

# 与 build_instructions.py 一致的类名表(中文名为 canonical,英文名用于匹配别称)
CLASSES = {
    1: ["苹果园", "apple orchard"],
    2: ["建筑物", "building"],
    3: ["裸地", "ground"],
    4: ["林地", "wood", "forest"],
    5: ["葡萄园", "vineyard"],
    6: ["道路", "road", "roads"],
}

PROMPT = (
    "这是一张遥感三联场景图:左=高光谱假彩色,中=主成分分析(PCA),右=LiDAR高度图。"
    "图像覆盖地面约96×96米。\n"
    "请逐类判断下列6类地物在图中是否可见,并找出面积占比最大的类。"
    "注意:图中通常只有1-3类可见,不要多列;看不清的类请判 false。\n"
    '只输出JSON,不要任何其他文字:\n'
    '{"苹果园": true或false, "建筑物": true或false, "裸地": true或false, '
    '"林地": true或false, "葡萄园": true或false, "道路": true或false, '
    '"dominant": "占比最大的类别名", "dominant_fraction_pct": 数字}'
)


def match_classes(text):
    """从回答文本中匹配类别(中英别名,大小写不敏感;ground 用词边界防 background 误匹配)。"""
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
    """从回答中抠出第一个 {...}(容代码围栏);失败返回 None。"""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val-ratio", type=float, default=0.15,
                    help="与 build_instructions 一致:manifest 前 15% 为 val")
    args = ap.parse_args()

    with open(f"{REPO}/data/tiles/manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    n_val = max(1, int(len(manifest) * args.val_ratio))
    val = manifest[:n_val]
    if args.limit:
        val = val[: args.limit]
    print(f"[eval] val tiles: {len(val)}/{len(manifest)}")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa")
    print("[eval] model loaded")

    rows, t0 = [], time.time()
    for i, t in enumerate(val):
        ids = np.load(f"{REPO}/data/tiles/{t['ids']}")
        vals, counts = np.unique(ids[ids > 0], return_counts=True)
        frac = {int(v): float(c) for v, c in zip(vals, counts / counts.sum())}
        gt_set = sorted(frac)
        gt_dom = max(frac, key=frac.get)

        img = f"{REPO}/data/tiles/{t['scene']}"
        messages = [{"role": "user", "content": [
            {"type": "image", "image": f"file://{img}"},
            {"type": "text", "text": PROMPT}]}]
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
            per_class = None
        else:
            # 逐类 true/false 判定(v2 prompt);兼容旧版 classes_present 列表
            per_class = {}
            for cid, names in CLASSES.items():
                canon = names[0]
                if canon in obj:
                    per_class[cid] = bool(obj[canon])
                elif "classes_present" in obj:
                    lst = " ".join(map(str, obj["classes_present"]))
                    per_class[cid] = cid in match_classes(lst)
            pred_set = sorted(c for c, v in per_class.items() if v) if per_class \
                else match_classes(json.dumps(obj, ensure_ascii=False))
            dom_raw = str(obj.get("dominant", ""))
            m = match_classes(dom_raw)
            pred_dom = m[0] if m else None
            try:
                pred_pct = float(obj.get("dominant_fraction_pct"))
            except (TypeError, ValueError):
                pred_pct = None

        inter = len(set(pred_set) & set(gt_set))
        p = inter / len(pred_set) if pred_set else 0.0
        r = inter / len(gt_set) if gt_set else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        # 逐类二分类准确率(6 个决策)
        cls_acc = None
        if per_class:
            correct = sum(1 for c, v in per_class.items() if v == (c in gt_set))
            cls_acc = correct / len(CLASSES)
        gt_pct = frac[gt_dom] * 100
        abs_err = abs(pred_pct - gt_pct) if pred_pct is not None else None
        rows.append({
            "tile": t["scene"], "gt_set": gt_set, "gt_dom": gt_dom, "gt_pct": round(gt_pct, 1),
            "pred_set": pred_set, "pred_dom": pred_dom, "pred_pct": pred_pct,
            "set_p": round(p, 3), "set_r": round(r, 3), "set_f1": round(f1, 3),
            "cls_acc": round(cls_acc, 3) if cls_acc is not None else None,
            "dom_ok": pred_dom == gt_dom,
            "pct_abs_err": round(abs_err, 1) if abs_err is not None else None,
            "pct_within_10": (abs_err <= 10) if abs_err is not None else None,
            "json_ok": obj is not None,
            "raw": answer[:250],
        })
        print(f"[eval {i+1}/{len(val)}] f1={rows[-1]['set_f1']} cls_acc={rows[-1]['cls_acc']} "
              f"dom_ok={rows[-1]['dom_ok']} json={rows[-1]['json_ok']} raw={answer[:60]!r}")

    n = len(rows)
    summary = {
        "model": args.model, "n_val": n, "seconds": round(time.time() - t0, 1),
        "set_precision": round(np.mean([r["set_p"] for r in rows]), 3),
        "set_recall": round(np.mean([r["set_r"] for r in rows]), 3),
        "set_f1_macro": round(np.mean([r["set_f1"] for r in rows]), 3),
        "cls_acc_macro": round(np.mean([r["cls_acc"] for r in rows
                                        if r["cls_acc"] is not None]), 3)
        if any(r["cls_acc"] is not None for r in rows) else None,
        "dominant_acc": round(np.mean([r["dom_ok"] for r in rows]), 3),
        "pct_abs_err_mean": round(np.mean([r["pct_abs_err"] for r in rows
                                           if r["pct_abs_err"] is not None]), 1)
        if any(r["pct_abs_err"] is not None for r in rows) else None,
        "pct_within_10_rate": round(np.mean([r["pct_within_10"] for r in rows
                                             if r["pct_within_10"] is not None]), 3)
        if any(r["pct_within_10"] is not None for r in rows) else None,
        "json_parse_rate": round(np.mean([r["json_ok"] for r in rows]), 3),
    }
    os.makedirs(f"{REPO}/data", exist_ok=True)
    with open(f"{REPO}/data/eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    print("[eval] SUMMARY:", json.dumps(summary, ensure_ascii=False))
    print("[eval] saved -> data/eval_results.json")


if __name__ == "__main__":
    main()
