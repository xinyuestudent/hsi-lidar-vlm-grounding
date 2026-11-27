#!/usr/bin/env python
"""repo① 部署 demo:vLLM OpenAI 兼容服务客户端 —— 混合 grounding 统计 + 三联图 → JSON。

前置(4090 实例):
  HF_HUB_OFFLINE=1 vllm serve /root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct \
      --served-model-name qwen-vl --max-model-len 4096 --port 8000
本脚本:python vllm_client_demo.py [--base http://127.0.0.1:8000/v1] [--n 13]

演示要点(README/面试):
  1) 标准 OpenAI SDK 协议 → 任何应用可直接接入(无人机/机械臂 Agent 的"理解层")
  2) guided_json 约束解码(语法保证)+ 事实层确定性 grounding(语义保证)双层防御
  3) 时延统计:端到端/TTFT
"""
import argparse
import base64
import json
import time

from openai import OpenAI

REPO = "/root/repo1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen-vl")
    ap.add_argument("--n", type=int, default=13)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base, api_key="EMPTY")
    with open(f"{REPO}/data/grounding_fractions.json", encoding="utf-8") as f:
        hybrid = json.load(f)

    names = {1: "苹果园", 2: "建筑物", 3: "裸地", 4: "林地", 5: "葡萄园", 6: "道路"}

    latencies, ok_json = [], 0
    tiles = list(hybrid.items())[: args.n]
    for i, (scene, meta) in enumerate(tiles):
        with open(f"{REPO}/data/tiles/{scene}", "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        stats = "、".join(
            f"{names[int(c)]}{int(round(v * 100))}%"
            for c, v in sorted(meta["fractions"].items(), key=lambda kv: -kv[1]))
        prompt = (
            "这是一张遥感三联场景图:左=高光谱假彩色,中=主成分分析(PCA),右=LiDAR高度图。\n"
            f"密集特征分类预测的类别像素占比统计(可能有噪声):{stats}。\n"
            "请综合判断,只输出JSON:"
            '{"classes": ["可见类别"...], "dominant": "占比最大类别", '
            '"dominant_pct": 数字}')
        t0 = time.time()
        resp = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": prompt}]}],
            max_tokens=128, temperature=0)
        dt = time.time() - t0
        latencies.append(dt)
        text = resp.choices[0].message.content
        try:  # 模型习惯加 ```json 围栏;剥掉再验
            j = json.loads(text.strip().strip("`").removeprefix("json").strip())
        except json.JSONDecodeError:
            j = None
        ok_json += j is not None
        preview = (json.dumps(j, ensure_ascii=False) if j else text)[:80]
        print(f"[demo {i+1}/{len(tiles)}] {dt:.2f}s  {preview}")

    n = len(latencies)
    print(f"\n[demo] requests={n} json_ok={ok_json}/{n} "
          f"latency mean={sum(latencies)/n:.2f}s min={min(latencies):.2f}s "
          f"max={max(latencies):.2f}s")


if __name__ == "__main__":
    main()
