# vLLM 服务使用手册(repo① 部署)

> **一体化服务(推荐)**:`deploy/pipeline_service.py` 已把 **DD-CMSE 感知证据 + VLM 推理**打包成单一 API(端口 8010,前置 vLLM :8000):
> - `GET /health` 存活 | `GET /tiles` 可分析列表
> - `GET /analyze/{scene}` 完整分析:自动查证据(DD-CMSE 优先/kNN 回退)→ 组装 prompt → 调 VLM → 结构化返回
> - `GET /compare/{scene}` 有/无证据对照(演示 grounding 价值的最直观接口)
> - `POST /analyze_custom` 任意图 + 自带统计(b64 + stats)
>
> ```bash
> # 启动(vLLM 就绪后)
> cd /root/repo1/deploy && nohup python pipeline_service.py > /root/pipeline.log 2>&1 &
> # 实测(Windows 经 SSH 通道):/analyze 自动完成查证+推理,0.93s;
> # /compare tile_0006:有证据="林地62%"(正确),无证据="植被70%"(泛泛而谈)
> ```
>
> 后续 repo② 的 LangGraph Agent、repo④ 无人机选点,接的都是这个 8010 端点(而非裸 vLLM)。
> 升级方向:新图走 `/analyze_custom` 需自带统计;完整"任意图→DD-CMSE 在线推理→统计"需要把 DD-CMSE 推理也服务化(其训练实例当前无 GPU)。

---

# vLLM 裸服务用法(底层)

> 服务位置:4090 实例(westc)8000 端口,模型名 `qwen-vl`,协议 = 标准 OpenAI API
> 完整演示:`deploy/vllm_client_demo.py`(带图 + grounding 统计 + 延迟统计)

## 0. 服务管理

```bash
# 启动(4090 实例内,后台)
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base
HF_HUB_OFFLINE=1 nohup vllm serve /root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct \
    --served-model-name qwen-vl --max-model-len 4096 --port 8000 \
    > /root/vllm_serve.log 2>&1 &

# 健康检查(返回模型列表即就绪;启动约 1-3 分钟)
curl http://127.0.0.1:8000/v1/models

# 停止(用完关!按量计费)
pkill -f "vllm serv[e]"   # 注意括号技巧,防自杀
```

## 1. 姿势一:实例内 curl(最快验证)

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen-vl", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 40}'
```

## 2. 姿势二:OpenAI SDK(推荐,任何语言通用)

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

# 纯文本
r = client.chat.completions.create(
    model="qwen-vl",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=100, temperature=0)
print(r.choices[0].message.content)

# 带图(本地图 → base64)
import base64
b64 = base64.b64encode(open("tile.png", "rb").read()).decode()
r = client.chat.completions.create(
    model="qwen-vl",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": "描述这张图"}]}],
    max_tokens=200, temperature=0)
```

## 3. 姿势三:从本地 Windows 调云端(SSH 隧道)

```bash
# 开隧道(本地 18000 → 实例 8000),保持窗口不关
ssh -p <port> -L 18000:127.0.0.1:8000 root@<your-autodl-endpoint>
# 然后本地任何程序访问:
base_url = "http://127.0.0.1:18000/v1"
```

实测:Windows → 隧道 → 云端 GPU,单次往返 **0.36s**。

## 4. 进阶:约束 JSON 输出(guided decoding)

vLLM 原生支持 JSON schema 约束(语法 100% 合法):

```python
schema = {"type": "object",
          "properties": {"classes": {"type": "array", "items": {"type": "string"}},
                         "dominant": {"type": "string"}},
          "required": ["classes", "dominant"]}
r = client.chat.completions.create(
    model="qwen-vl", messages=messages, max_tokens=200, temperature=0,
    extra_body={"guided_json": schema})   # vLLM 扩展参数
```

注:约束解码只保证**语法**合法;语义对错仍靠事实层 grounding(本项目的双层防御设计)。

## 5. 常用参数速查

| 参数 | 作用 | 本项目取值 |
|---|---|---|
| `max_tokens` | 生成长度上限 | 128-256(防跑飞) |
| `temperature` | 采样温度 | 0(评测/事实类任务贪心) |
| `--max-model-len` | 上下文上限(启动参数) | 4096(省显存) |
| `--gpu-memory-utilization` | 显存占比(启动参数) | 默认 0.9 |
| `extra_body.guided_json` | JSON schema 约束 | 可选 |

## 6. 与后续 repo 的衔接

- **repo②(具身 Agent)**:LangGraph 的 "VLM 节点" 就是对这个 endpoint 的一个 HTTP 调用 —— agent 工具 = 函数封装的 HTTP request
- **repo④(无人机)**:VLM 选停机坪 = 传相机帧 + 候选点描述 → JSON 返回选择
- **批量评测**:concurrent 并发多请求(vLLM continuous batching 自动排队),吞吐远高于逐个调
