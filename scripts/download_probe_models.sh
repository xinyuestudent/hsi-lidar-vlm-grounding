#!/usr/bin/env bash
# 下载 CLIP ViT-L/14 与 DINOv2-base(AutoDL 学术加速直连 huggingface.co)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base
source /etc/network_turbo
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_DISABLE_XET=1  # 加速代理不支持 Xet 协议(401),强制回退普通 HTTP

python - <<'EOF' > /root/probe_download.log 2>&1
import os
from huggingface_hub import snapshot_download

os.environ.pop("HF_ENDPOINT", None)  # 走加速代理直连 huggingface.co
targets = [
    ("openai/clip-vit-large-patch14", "/root/autodl-tmp/models/clip-vit-large-patch14"),
    ("facebook/dinov2-base", "/root/autodl-tmp/models/dinov2-base"),
]
ok = []
for repo, dst in targets:
    print(f"try {repo}", flush=True)
    snapshot_download(repo, local_dir=dst,
                      allow_patterns=["*.json", "*.txt", "*.safetensors",
                                      "*.model", "*.pth"])
    ok.append(dst)
    print(f"got {repo}", flush=True)
print("DONE", ok, flush=True)
EOF
echo "probe download bg started"
