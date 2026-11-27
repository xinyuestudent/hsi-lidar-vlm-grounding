#!/usr/bin/env python
"""v0 冒烟:Qwen2.5-VL-7B 加载 + 单 tile 推理(云端 4090)。

用法(云端): python smoke_infer.py [tile_relpath]
预期:首次运行先下模型(~16GB,HF_HOME=/root/autodl-tmp/hf),后续秒级加载。
"""
import glob
import os
import sys

os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"  # ModelScope 本地目录(Hub id 需联网)
REPO = "/root/repo1"


def main():
    tile = sys.argv[1] if len(sys.argv) > 1 else sorted(
        glob.glob(f"{REPO}/data/tiles/scene/*.png"))[0]
    print(f"[smoke] tile = {tile}")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa")
    print("[smoke] model loaded")

    q = ("这是一张由高光谱假彩色、主成分分析和LiDAR高度图组成的三联遥感场景图。"
         "请用一句话描述图中的主要地物。")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": f"file://{tile}"},
        {"type": "text", "text": q}]}]
    from qwen_vl_utils import process_vision_info
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt").to("cuda:0")

    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    gen = out[:, inputs.input_ids.shape[1]:]
    answer = processor.batch_decode(gen, skip_special_tokens=True)[0]
    print("[smoke] ANSWER:", answer)
    print(f"[smoke] prompt shape: {tuple(inputs.input_ids.shape)}")


if __name__ == "__main__":
    main()
