#!/usr/bin/env python
"""Route C 一体化服务:DD-CMSE 感知证据 + VLM 推理,单一 API 对外。

架构:
  客户端 → FastAPI(:8010)→ [查 grounding 证据: DD-CMSE 优先/kNN 回退]
                          → [组装证据 prompt] → vLLM(:8000) → 结构化返回

端点:
  GET  /health                    存活检查
  GET  /tiles                     可分析的 tile 列表
  GET  /analyze/{scene}           完整分析(证据查找 + VLM + 结果)
  POST /analyze_custom            任意图 + 自带统计(b64_image + stats)
  GET  /compare/{scene}           有/无证据对照(直观展示 grounding 价值)

运行(4090 实例,前置: vLLM 已在 :8000):
  pip install -q fastapi uvicorn
  nohup python pipeline_service.py > /root/pipeline.log 2>&1 &
  # 或: uvicorn pipeline_service:app --host 0.0.0.0 --port 8010
"""
import base64
import json
import os
import time

from fastapi import FastAPI
from openai import OpenAI
from PIL import Image

REPO = "/root/repo1"
VLM_MODEL = "qwen-vl"
_client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

with open(f"{REPO}/data/grounding_fractions.json", encoding="utf-8") as f:
    _HYBRID = json.load(f)  # {scene: {fractions, source, dd_coverage}}

CLASS_NAMES = {1: "苹果园", 2: "建筑物", 3: "裸地",
               4: "林地", 5: "葡萄园", 6: "道路"}

PROMPT_TMPL = (
    "这是一张遥感三联场景图:左=高光谱假彩色,中=主成分分析(PCA),右=LiDAR高度图。\n"
    "密集特征分类预测的类别像素占比统计(可能有噪声):{stats}。\n"
    "请综合判断,只输出JSON:"
    '{{"classes": ["可见类别"...], "dominant": "占比最大类别", "dominant_pct": 数字}}'
)
PROMPT_NOEVID = (
    "这是一张遥感三联场景图:左=高光谱假彩色,中=主成分分析(PCA),右=LiDAR高度图。\n"
    "请判断图中可见的地物类别与占比最大的类别。通常只有1-3类可见。\n"
    '只输出JSON:{{"classes": [...], "dominant": "...", "dominant_pct": 数字}}'
)


def _b64(scene):
    with open(f"{REPO}/data/tiles/{scene}", "rb") as f:
        return base64.b64encode(f.read()).decode()


def _stats_text(fractions):
    return "、".join(f"{CLASS_NAMES[int(c)]}{int(round(v * 100))}%"
                     for c, v in sorted(fractions.items(), key=lambda kv: -kv[1]))


def _vlm_call(b64_img: str, prompt: str):
    t0 = time.time()
    r = _client.chat.completions.create(
        model=VLM_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
            {"type": "text", "text": prompt}]}],
        max_tokens=128, temperature=0)
    dt = time.time() - t0
    text = r.choices[0].message.content.strip()
    try:
        parsed = json.loads(text.strip("`").removeprefix("json").strip())
    except json.JSONDecodeError:
        parsed = None
    return {"vlm_latency_s": round(dt, 2), "raw": text,
            "parsed": parsed or {"_note": "JSON 解析失败", "raw": text}}


def _pipeline(scene: str, fractions: dict, source: str, coverage=None, with_evidence=True):
    b64 = _b64(scene)
    if with_evidence:
        prompt = PROMPT_TMPL.replace("{stats}", _stats_text(fractions))
    else:
        prompt = PROMPT_NOEVID
    out = _vlm_call(b64, prompt)
    dom = None
    if out["parsed"] and isinstance(out["parsed"].get("dominant"), str):
        for c, n in CLASS_NAMES.items():
            if n in out["parsed"]["dominant"]:
                dom = n
    return {"tile": scene,
            "grounding": {"source": source, "dd_coverage": coverage,
                          "stats_text": _stats_text(fractions) if with_evidence else None},
            "evidence_used": with_evidence,
            "dominant_final": dom or (max(fractions, key=fractions.get) and
                                      CLASS_NAMES.get(max(fractions, key=fractions.get))) if fractions else None,
            **out}


app = FastAPI(title="HSI-LiDAR × VLM Route C 服务", version="0.3")


@app.get("/health")
def health():
    return {"status": "ok", "vlm": VLM_MODEL, "tiles_loaded": len(_HYBRID)}


@app.get("/tiles")
def tiles():
    return [{"tile": s, "source": v["source"], "dd_coverage": v["dd_coverage"]}
            for s, v in _HYBRID.items()]


@app.get("/analyze/{scene:path}")
def analyze(scene: str, with_evidence: bool = True):
    if scene not in _HYBRID:
        return {"error": f"unknown tile {scene}; see /tiles", "hint":
                "任意新图请走 POST /analyze_custom 并自带感知统计"}
    v = _HYBRID[scene]
    return _pipeline(scene, v["fractions"], v["source"], v["dd_coverage"],
                     with_evidence=with_evidence)


@app.post("/analyze_custom")
def analyze_custom(body: dict):
    """body: {b64_image: str, stats: {"1": 0.42, ...}(类别id字符串→占比), source: str}"""
    if not body.get("b64_image") or not body.get("stats"):
        return {"error": "need b64_image + stats(类别id→占比)"}
    frac = {int(k): float(v) for k, v in body["stats"].items()}
    out = _pipeline("(custom)", frac, body.get("source", "user-provided"),
                    with_evidence=True)
    return out


@app.get("/compare/{scene:path}")
def compare(scene: str):
    """有/无证据对照 —— 直观展示 grounding 价值。"""
    if scene not in _HYBRID:
        return {"error": f"unknown tile {scene}"}
    v = _HYBRID[scene]
    return {"with_evidence": _pipeline(scene, v["fractions"], v["source"],
                                       v["dd_coverage"], with_evidence=True),
            "without_evidence": _pipeline(scene, v["fractions"], v["source"],
                                          v["dd_coverage"], with_evidence=False)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8010)
