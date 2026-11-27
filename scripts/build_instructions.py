#!/usr/bin/env python
"""Route A+C: build instruction/QA JSONL from rendered tiles + class-id maps.

Usage : python -I build_instructions.py --manifest data/tiles/manifest.json --out data/instr
Output: train.jsonl / val.jsonl,每行 {"id","image","messages":[{role,content},...]}
划分  : train/val 按 tile 顺序的空间连续块划分(前 15% 为 val)防泄漏
        —— TODO 确认各基准的空间块定义,必要时按航带/整块划分
"""
import argparse
import json
import os

import numpy as np

# TODO(数据集适配): 类名。Trento(6 类)示例已填,其他基准按需改
CLASS_NAMES = {
    1: "苹果园(apple orchard)", 2: "建筑物(building)", 3: "裸地(ground)",
    4: "林地(wood)", 5: "葡萄园(vineyard)", 6: "道路(road)",
}
MIN_FRACTION = 0.02   # 类别占比阈值:低于此视为"少量/零星"
DOMINANT = 0.45       # 主导类阈值


def tile_stats(cls: np.ndarray) -> dict:
    vals, counts = np.unique(cls[cls > 0], return_counts=True)
    total = max(int(counts.sum()), 1)
    return {int(v): float(c) for v, c in zip(vals, counts / total)}


def names(ks) -> str:
    return "、".join(CLASS_NAMES.get(k, f"class{k}") for k in ks)


def make_qa(stats: dict) -> list:
    """由统计量生成模板化 QA;诊断/建议类模板 TODO 接入领域话术(样地、长势、管理)。"""
    present = sorted(stats, key=lambda k: -stats[k])
    qa = []

    qa.append((
        "这张由高光谱假彩色、主成分和高度图组成的三联场景图里,主要有哪些地物类型?",
        f"图中包含:{names(present)}。其中占比最高的是{CLASS_NAMES.get(present[0])},"
        f"约占{stats[present[0]]:.0%}。"))

    dom = [k for k in present if stats[k] >= DOMINANT]
    if dom:
        minor = [k for k in present if stats[k] < MIN_FRACTION]
        tail = (f"同时存在少量{names(minor)},呈零星分布。" if minor
                else "地物组成相对单一。")
        qa.append(("请判断该地块的主导地物及其分布特征。",
                   f"主导地物为{names(dom)}。" + tail))

    qa.append((
        "如果要在该区域开展精细化农业管理,你会优先关注哪一类地块?为什么?",
        f"从地物构成看({names(present)}),优先关注{CLASS_NAMES.get(present[0])}地块:"
        f"它是主导类型(约{stats[present[0]]:.0%}),管理措施的收益面最大。"))  # TODO: 领域化改写
    return qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    tiles_dir = os.path.dirname(args.manifest)

    n_val = int(len(manifest) * args.val_ratio)
    split = {"val": manifest[:n_val], "train": manifest[n_val:]}  # 空间连续分块 → 防泄漏

    os.makedirs(args.out, exist_ok=True)
    for part, tiles in split.items():
        rows = []
        for t in tiles:
            cls = np.load(os.path.join(tiles_dir, t["ids"]))
            stats = tile_stats(cls)
            if not stats:
                continue
            for q, a in make_qa(stats):
                rows.append({"id": f"{t['id']}_{len(rows)}", "image": t["scene"],
                             "messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": a}]})
        path = os.path.join(args.out, f"{part}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[build_instructions] {part}: {len(tiles)} tiles -> {len(rows)} QA -> {path}")


if __name__ == "__main__":
    main()
