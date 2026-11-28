#!/usr/bin/env python
"""v0.3 D4:检测 grounding 评测 —— SpecDETR 计数证据注入 VLM(SPOD,8 类点目标)。

A/B 对照(同一批 cube):
  A with_evidence : 候选类别菜单 + SpecDETR 检测统计("检测到N个目标:FG×3、MP×1...")
  B without       : 仅候选类别菜单(VLM 裸看渲染图)
指标:
  class_presence_f1(检测类目集合 vs GT 集合)、dominant_acc(最常见类)、
  count_abs_err(总数绝对误差)、evidence_faithfulness(A 的回答 vs SpecDETR 统计)
输出: /root/repo1/data/detection_grounding_results.json

前置: test.py 已完成且落 pkl(SpecDETR.pkl);渲染 tiles_spod/scene/*.png 就绪。
用法: python -I detection_grounding_eval.py [--n 100] [--model /root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct]
"""
import argparse
import base64
import json
import os
import pickle
import random
import re
import time

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

REPO = "/root/repo1"
PKL = "/root/v03/SpecDETR_code/work_dirs/SpecDETR/SPOD/SpecDETR.pkl"
ANN = "/root/v03/SPOD_data/annotations/test.json"
CLASSES = {1: "CB", 2: "MP", 3: "FG", 4: "NP", 5: "LO", 6: "K_N", 7: "P_O", 8: "V_Y_W"}

PROMPT_A = (
    "这是一张 128×128 的高光谱目标检测场景块三联图(左:假彩色,中:PCA,右:均值亮度)。\n"
    "候选目标类别(材料编码):CB、MP、FG、NP、LO、K_N、P_O、V_Y_W。\n"
    "光谱检测模型在该场景块的检测统计(可能有噪声):{stats}。\n"
    "请结合图像与检测统计,只输出JSON:"
    '{{"classes": ["出现的目标类别"...], "dominant": "数量最多的类别", '
    '"count": 该场景块中目标总数}}'
)
PROMPT_B = (
    "这是一张 128×128 的高光谱目标检测场景块三联图(左:假彩色,中:PCA,右:均值亮度)。\n"
    "候选目标类别(材料编码):CB、MP、FG、NP、LO、K_N、P_O、V_Y_W。\n"
    "请判断图中出现了哪些类别的目标、数量最多的类别与目标总数。注意:目标可能小于一个像素,通常每块只有0-4类。\n"
    '只输出JSON:{{"classes": [...], "dominant": "...", "count": 数字}}'
)


def gt_counts(ann):
    imgs = {im["id"]: im["file_name"] for im in ann["images"]}
    out = {}
    for iid, fname in imgs.items():
        cnt = {}
        for a in ann["annotations"]:
            if a["image_id"] == iid:
                c = a["category_id"]
                cnt[c] = cnt.get(c, 0) + 1
        out[f"scene/{fname.replace('.npy', '.png')}"] = cnt
    return out


def det_counts(pkl_path):
    with open(pkl_path, "rb") as f:
        results = pickle.load(f)
    ann = json.load(open(ANN, encoding="utf-8"))
    fname_by_id = {im["id"]: im["file_name"] for im in ann["images"]}
    order = [im["id"] for im in ann["images"]]  # pkl 顺序 = 数据集顺序
    out = {}
    for iid, res in zip(order, results):
        inst = res.get("pred_instances", res) if isinstance(res, dict) else res
        labels = np.asarray(inst["labels"])
        scores = np.asarray(inst["scores"])
        cnt = {}
        for c, s in zip(labels, scores):
            if float(s) >= 0.05:  # 低分过滤(与论文口径无关,演示用)
                cid = int(c) + 1  # mm labels 0-based
                cnt[cid] = cnt.get(cid, 0) + 1
        out[f"scene/{fname_by_id[iid].replace('.npy', '.png')}"] = cnt
    return out


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def stats_text(cnt):
    if not cnt:
        return "未检测到任何目标(0 个)"
    total = sum(cnt.values())
    return (f"共{total}个目标:" +
            "、".join(f"{CLASSES[c]}×{n}" for c, n in sorted(cnt.items(), key=lambda kv: -kv[1])))


def grade(pred_classes, pred_dom, pred_count, gt_cnt):
    gt_set = set(gt_cnt)
    f1 = 0.0
    if pred_classes:
        inter = len(set(pred_classes) & gt_set)
        p = inter / len(pred_classes)
        r = inter / len(gt_set) if gt_set else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
    dom_gt = max(gt_cnt, key=gt_cnt.get) if gt_cnt else None
    gt_total = sum(gt_cnt.values())
    cerr = abs((pred_count or 0) - gt_total)
    return {"set_f1": round(f1, 3), "dom_ok": pred_dom == dom_gt,
            "count_abs_err": cerr,
            "count_within_2": bool(cerr <= max(2, int(0.25 * gt_total)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n", type=int, default=100, help="随机抽 n 个 cube 做评测")
    args = ap.parse_args()

    ann = json.load(open(ANN, encoding="utf-8"))
    gt = gt_counts(ann)
    det = det_counts(PKL)
    common = sorted(set(gt) & set(det))
    random.seed(42)
    sample = random.sample(common, min(args.n, len(common)))
    print(f"[dge] cubes: {len(sample)}/{len(common)} (gt∩det)")

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa")

    def ask(b64, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": f"data:image/png;base64,{b64}"},
            {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        from PIL import Image as PImage
        import io
        img = PImage.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        imgs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=imgs, padding=True,
                           return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            o = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        return processor.batch_decode(o[:, inputs.input_ids.shape[1]:],
                                      skip_special_tokens=True)[0]

    rows = {"with_evidence": [], "without": []}
    t0 = time.time()
    for i, scene in enumerate(sample):
        with open(f"{REPO}/data/tiles_spod/{scene}", "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        gt_cnt = gt[scene]
        det_cnt = det[scene]

        for arm, prompt in (
            ("with_evidence", PROMPT_A.replace("{stats}", stats_text(det_cnt))),
            ("without", PROMPT_B)):
            ans = ask(b64, prompt)
            obj = parse_json(ans)
            classes, dom, cnt = [], None, None
            if obj:
                raw = obj.get("classes", [])
                classes = [next((cid for cid, n in CLASSES.items() if n in str(c)), None)
                           for c in raw]
                classes = sorted({c for c in classes if c})
                d = str(obj.get("dominant", ""))
                m = [cid for cid, n in CLASSES.items() if n in d]
                dom = m[0] if m else None
                try:
                    cnt = int(obj.get("count"))
                except (TypeError, ValueError):
                    cnt = None
            g = grade(classes, dom, cnt, gt_cnt)
            g.update({"tile": scene, "gt": {CLASSES[k]: v for k, v in gt_cnt.items()},
                      "det": {CLASSES[k]: v for k, v in det_cnt.items()},
                      "json_ok": obj is not None, "raw": ans[:150]})
            rows[arm].append(g)
        if (i + 1) % 20 == 0:
            print(f"[dge {i+1}/{len(sample)}] {time.time()-t0:.0f}s", flush=True)

    def summarize(rs):
        return {"n": len(rs),
                "set_f1_macro": round(float(np.mean([r["set_f1"] for r in rs])), 3),
                "dominant_acc": round(float(np.mean([r["dom_ok"] for r in rs])), 3),
                "count_abs_err_mean": round(float(np.mean([r["count_abs_err"] for r in rs])), 1),
                "count_within_tol_rate": round(float(np.mean([r["count_within_2"] for r in rs])), 3),
                "json_parse_rate": round(float(np.mean([r["json_ok"] for r in rs])), 3)}

    summary = {k: summarize(v) for k, v in rows.items()}
    print("[dge] SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
    with open(f"{REPO}/data/detection_grounding_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows,
                   "seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=1)
    print("[dge] saved -> data/detection_grounding_results.json")


if __name__ == "__main__":
    main()
