#!/usr/bin/env bash
# ModelScope 后台下载 Qwen2.5-VL-7B(日志 /root/download.log)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate base
pkill -f "modelscope" 2>/dev/null
sleep 1
export MODEL_DIR=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
python - <<'EOF' > /root/download.log 2>&1 &
from modelscope import snapshot_download
p = snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', local_dir='/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct')
print('DONE', p, flush=True)
EOF
echo "BG started"
