#!/usr/bin/env python
"""Route C VLM 阶段:混合 grounding 统计(DD-CMSE 优先/kNN 回退)作为文本证据 → Qwen-VL。

复用 grounding_eval 的 vlm_eval/aggregate;evidence 来自 /root/repo1/data/grounding_fractions.json。
输出 /root/repo1/data/ddcmse_grounding_results.json
"""
import json
import sys
import time

sys.path.insert(0, "/root/repo1/train")
from grounding_eval import REPO, aggregate, load_manifest, vlm_eval  # noqa: E402

VLM_PATH = "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"


def main():
    manifest = load_manifest()
    with open(f"{REPO}/data/grounding_fractions.json", encoding="utf-8") as f:
        hybrid = json.load(f)
    stats = {s: {int(c): float(v) for c, v in v["fractions"].items()}
             for s, v in hybrid.items()}  # JSON 键恒为字符串,转回 int

    t0 = time.time()
    rows = vlm_eval(manifest, stats, VLM_PATH)
    summary = aggregate(rows)
    print("[routeC] vlm_stats_hybrid:", json.dumps(summary, ensure_ascii=False), flush=True)

    with open(f"{REPO}/data/ddcmse_grounding_results.json", "w", encoding="utf-8") as f:
        json.dump({"vlm_stats_hybrid": {"summary": summary, "rows": rows},
                   "seconds": round(time.time() - t0, 1)}, f,
                  ensure_ascii=False, indent=1)
    print("[routeC] saved -> data/ddcmse_grounding_results.json")


if __name__ == "__main__":
    main()
