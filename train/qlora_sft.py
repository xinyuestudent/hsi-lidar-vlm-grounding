#!/usr/bin/env python
"""QLoRA SFT for Qwen-VL on HSI+LiDAR scene QA. 目标:单张 4090 24G 跑通。

Usage :
  冒烟:python -I qlora_sft.py --data ../data/instr/train.jsonl --max_samples 32 --max_steps 8
  正式:python -I qlora_sft.py --data ../data/instr/train.jsonl --epochs 3

更省事的替代:LLaMA-Factory(WebUI/一条命令),本周通管道优先用它;
本脚本留作完全可控的对照实现(面试讲得出每一步在干嘛)。
"""
import argparse
import json

import torch
from PIL import Image
from transformers import (AutoProcessor, AutoModelForImageTextToText,
                          BitsAndBytesConfig, TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"  # TODO: 启动前查最新开源版并替换
LORA_TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
               "gate_proj", "up_proj", "down_proj"]  # 只挂 LLM 侧;视觉塔先不动(Route A 图已是 RGB)


class SceneQADataset(torch.utils.data.Dataset):
    def __init__(self, path, images_dir, max_samples=None):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if max_samples:
            self.rows = self.rows[:max_samples]
        self.images_dir = images_dir

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"image": Image.open(f"{self.images_dir}/{r['image']}").convert("RGB"),
                "messages": r["messages"]}


class Collator:
    """chat template 展开 + prompt 部分打 -100 label(只对 assistant 回复算 loss)。"""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        texts, imgs = [], []
        for ex in batch:
            texts.append(self.processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False))
            imgs.append(ex["image"])
        enc = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        labels = enc.input_ids.clone()
        labels[enc.attention_mask == 0] = -100
        # TODO(版本相关): Qwen-VL 的 processor 对图像 token 有特殊展开;
        # 精确的 prompt-mask 需按 tokenizer 的 image_token_id 对齐。
        # 冒烟阶段先全 token 计算 loss,正式训练前补上 mask(或直接用 LLaMA-Factory)。
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--images-dir", default="../data/tiles")
    ap.add_argument("--out", default="../ckpt/qlora-adapter")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    quant = BitsAndBytesConfig(  # QLoRA:4bit NF4 + 双重量化
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, quantization_config=quant, device_map="auto",
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=LORA_TARGET,
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    ds = SceneQADataset(args.data, args.images_dir, args.max_samples)
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine",
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, save_strategy="steps", save_steps=50, report_to="tensorboard",
        remove_unused_columns=False, dataloader_num_workers=2)
    Trainer(model=model, args=targs, train_dataset=ds,
            data_collator=Collator(processor)).train()
    model.save_pretrained(args.out)
    print(f"[qlora_sft] adapter saved → {args.out}")


if __name__ == "__main__":
    main()
