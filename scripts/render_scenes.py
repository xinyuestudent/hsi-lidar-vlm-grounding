#!/usr/bin/env python
"""Route A: render co-registered airborne HSI + LiDAR into VLM-readable scene tiles.

两种输入方式:
  1) 融合基准三件套(推荐,如 Trento): --hsi HSI_Trento.mat --dsm Lidar_Trento.mat --gt GT_Trento.mat
     (自动取各文件内唯一的数据 key)
  2) 单文件: --mat scene.mat (内含 hsi/dsm/gt 三个 key,见 MAT_KEYS)

Output: scene tiles (false-color | PCA | height 三联面板) + cls tiles + ids .npy + manifest.json
Usage : python -I render_scenes.py --hsi ... --dsm ... --gt ... --out data/tiles --tile 128 --stride 64

Trento 实测(2026-11-27): H=166×W=600×63 bands,DSM 0-20.15m,6 类,标注率 44% → tile 128/stride 64。
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.io import loadmat

# ---- 数据集适配区 ----------------------------------------------------------
# 假彩色 (NIR, Red, Green) 波段索引 —— Trento 63 波段 402-997nm(~9.6nm/step)近似:
#   NIR~850nm→47, Red~660nm→27, Green~550nm→15
FALSE_COLOR_BANDS = (47, 27, 15)
# 单文件模式的 key 名(TODO 若无此格式可删)
MAT_KEYS = {"hsi": "HSI", "dsm": "DSM", "gt": "GT"}
# ---------------------------------------------------------------------------

PALETTE = np.array(
    [[0, 0, 0], [200, 60, 60], [60, 120, 220], [240, 200, 60],
     [80, 170, 80], [150, 90, 170], [130, 130, 130], [230, 140, 90],
     [60, 200, 200], [180, 220, 120], [30, 70, 140], [250, 250, 250]], dtype=np.uint8)


def stretch(x, lo=2, hi=98):
    """Percentile stretch → uint8."""
    a, b = np.percentile(x, [lo, hi])
    return (np.clip((x - a) / max(b - a, 1e-6), 0, 1) * 255).astype(np.uint8)


def load_one(path):
    """读单个 .mat,返回其中唯一的数据数组(key 名自动发现,v7.3 走 h5py)。"""
    try:
        raw = loadmat(path)
        keys = [k for k in raw if not k.startswith("__")]
        if len(keys) != 1:
            raise ValueError(f"expected 1 data key, got {keys}")
        return np.asarray(raw[keys[0]])
    except NotImplementedError:  # v7.3 HDF5(MATLAB 列主序 → 维度反转)
        import h5py
        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if not k.startswith("#")]
            if len(keys) != 1:
                raise ValueError(f"expected 1 data key, got {keys}")
            return np.asarray(f[keys[0]]).transpose()  # (..., b, w, h)→(h, w, b)


def load_scene(args):
    if args.hsi and args.dsm and args.gt:
        hsi = load_one(args.hsi).astype(np.float32)
        dsm = load_one(args.dsm).astype(np.float32)
        gt = load_one(args.gt).astype(np.int32)
    elif args.mat:
        raw = loadmat(args.mat)
        hsi = raw[MAT_KEYS["hsi"]].astype(np.float32)
        dsm = raw[MAT_KEYS["dsm"]].astype(np.float32)
        gt = raw[MAT_KEYS["gt"]].astype(np.int32)
    else:
        raise SystemExit("need --hsi/--dsm/--gt or --mat")
    if dsm.ndim == 3:
        dsm = dsm[..., 0]
    # 归一化到 [0,1](Trento 原始 DN 6-6427)
    if hsi.max() > 2.0:
        hsi = hsi / max(hsi.max(), 1e-6)
    return hsi, dsm, gt


def render_false_color(cube):
    bands = [b for b in FALSE_COLOR_BANDS if b < cube.shape[-1]]
    if len(bands) < 3:
        bands = [0, 1, 2]
    rgb = np.stack([cube[..., b] for b in bands], axis=-1)
    return stretch(rgb)


def pca_rgb(cube, n_samples=200_000, seed=0):
    """纯 numpy PCA: subsample 拟合 3 个主成分后全图投影,零额外依赖。"""
    h, w, c = cube.shape
    flat = cube.reshape(-1, c).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(flat), size=min(len(flat), n_samples), replace=False)
    sub = flat[idx]
    sub = sub - sub.mean(0, keepdims=True)
    cov = np.cov(sub, rowvar=False)
    eig_val, eig_vec = np.linalg.eigh(cov)          # 升序
    comps = eig_vec[:, -3:]                          # 前 3 主成分
    pcs = (flat - flat.mean(0, keepdims=True)) @ comps
    return stretch(pcs.reshape(h, w, 3))


def render_height(dsm):
    g = stretch(dsm)  # TODO: 有 DTM 时改 CHM = DSM - DTM
    return np.stack([g, g, g], axis=-1)


def colorize_gt(gt):
    return PALETTE[np.clip(gt, 0, len(PALETTE) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsi"); ap.add_argument("--dsm"); ap.add_argument("--gt")
    ap.add_argument("--mat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--stride", type=int, default=64)
    ap.add_argument("--min-valid", type=float, default=0.10,
                    help="有效(非背景)像素占比低于此值的切片丢弃")
    args = ap.parse_args()

    for sub in ("scene", "cls", "ids"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    hsi, dsm, gt = load_scene(args)
    assert hsi.shape[:2] == dsm.shape == gt.shape, f"shape mismatch: {hsi.shape[:2]} {dsm.shape} {gt.shape}"
    h, w = gt.shape
    tile = min(args.tile, h, w)  # 场景小于 tile 时取场景尺寸
    stride = min(args.stride, tile)
    print(f"[render_scenes] scene {h}x{w}x{hsi.shape[2]} bands, tile={tile}, stride={stride}")

    scene_rgb = np.concatenate(  # 三联面板:宽度 = 3W
        [render_false_color(hsi), pca_rgb(hsi), render_height(dsm)], axis=1)

    manifest, tid = [], 0
    for y in range(0, max(h - tile, 1) + 1, stride):
        for x in range(0, max(w - tile, 1) + 1, stride):
            y2, x2 = min(y + tile, h), min(x + tile, w)
            g = gt[y:y2, x:x2]
            if (g > 0).mean() < args.min_valid:
                continue
            if (y2 - y) < 0.75 * tile or (x2 - x) < 0.75 * tile:
                continue  # 边角残片(宽/高不足 3/4)丢弃,避免极端纵横比
            name = f"tile_{tid:04d}"
            Image.fromarray(scene_rgb[y:y2, x * 3:x2 * 3]).save(  # 三联图列坐标 ×3
                os.path.join(args.out, "scene", name + ".png"))
            Image.fromarray(colorize_gt(g)).save(
                os.path.join(args.out, "cls", name + ".png"))
            np.save(os.path.join(args.out, "ids", name + ".npy"), g)  # 无损类别 id
            manifest.append({"id": tid, "x": x, "y": y, "h": y2 - y, "w": x2 - x,
                             "scene": f"scene/{name}.png", "cls": f"cls/{name}.png",
                             "ids": f"ids/{name}.npy",
                             "classes_present": sorted(int(c) for c in np.unique(g) if c > 0)})
            tid += 1

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"[render_scenes] tiles={len(manifest)} -> {args.out}/manifest.json")


if __name__ == "__main__":
    main()
