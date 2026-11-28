#!/usr/bin/env bash
# v0.3 D1: SpecDETR SPOD 推理冒烟(自带环境激活,避免 nohup PATH 坑)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base
cd /root/v03/SpecDETR_code
python test.py --dataset SPOD --checkpoint /root/v03/SPOD_fusion_ckpt/epoch_100.pth "$@"
