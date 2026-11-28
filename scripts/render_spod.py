#!/usr/bin/env python
"""SPOD 检测场景渲染:128×128×30 HSI cube → HSI-only 三联面板(假彩色|PCA|均值亮度)。

与 repo① 的 HSI+LiDAR 三联不同:检测数据集无 DSM,第三面板用全波段均值亮度。
Usage: python -I render_spod.py --test-dir /root/v03/SPOD_data/test --ann /root/v03/SPOD_data/annotations/test.json --out /root/repo1/data/tiles_spod
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def stretch(x, lo=2, hi=98):
    a, b = np.percentile(x, [lo, hi])
    return (np.clip((x - a) / max(b - a, 1e-6), 0, 1) * 255).astype(np.uint8)


def pca_rgb(cube, n_samples=50_000, seed=0):
    h, w, c = cube.shape
    flat = cube.reshape(-1, c).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), size=min(len(flat), n_samples), replace=False)
    sub = flat[idx] - flat[idx].mean(0, keepdims=True)
    cov = np.cov(sub, rowvar=False)
    _, vec = np.linalg.eigh(cov)
    pcs = (flat - flat.mean(0, keepdims=True)) @ vec[:, -3:]
    return stretch(pcs.reshape(h, w, 3))


def render_cube(cube):
    """cube (H,W,C) float → HSI-only 三联 uint8 面板。"""
    c = cube.shape[-1]
    # 假彩色:取 1/4、1/2、3/4 深度处的三个波段(无波长元数据的通用近似)
    bands = [int(c * 0.75), int(c * 0.5), int(c * 0.25)]
    fc = stretch(np.stack([cube[..., b] for b in bands], axis=-1))
    pca = pca_rgb(cube)
    mean_b = stretch(cube.mean(axis=-1))
    height = np.stack([mean_b] * 3, axis=-1)
    return np.concatenate([fc, pca, height], axis=1)  # 宽 = 3W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with open(args.ann, encoding="utf-8") as f:
        d = json.load(f)
    imgs = {im["id"]: im for im in d["images"]}
    os.makedirs(os.path.join(args.out, "scene"), exist_ok=True)

    ids = sorted(imgs.keys())
    if args.limit:
        ids = ids[: args.limit]
    manifest = []
    for k, iid in enumerate(ids):
        im = imgs[iid]
        npy = os.path.join(args.test_dir, f"{im['id']}.npy")
        if not os.path.exists(npy):
            continue
        cube = np.load(npy).astype(np.float32)
        rgb = render_cube(cube)
        name = f"{im['id']}.png"
        Image.fromarray(rgb).save(os.path.join(args.out, "scene", name))
        manifest.append({"id": int(iid), "file_name": im["file_name"],
                         "scene": f"scene/{name}", "h": im["height"], "w": im["width"]})
        if (k + 1) % 100 == 0:
            print(f"[render_spod] {k+1}/{len(ids)}", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"[render_spod] rendered={len(manifest)} -> {args.out}/manifest.json")


if __name__ == "__main__":
    main()
