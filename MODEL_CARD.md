# 系统卡:System: HSI-LiDAR-VLM Grounding( repo① )

> 模型/系统名称:HSI-LiDAR-VLM Grounding Pipeline(v0.3 / Route C)
> 日期:2026-11-28 | 基础模型:Qwen2.5-VL-7B-Instruct(零样本,未微调)
> 评测集:机载 Trento 基准(166×600,63 波段 HSI + LiDAR DSM,6 类)13 个 80×80 无重叠切片

## 1. 系统概述

本系统将机载高光谱(HSI)+ LiDAR 数据接入视觉语言模型(VLM),实现地块级地物问答与占比量化。核心架构为**分工式 grounding**:

```
HSI+LiDAR 场景 ──┬─ 三联渲染图(假彩色|PCA|高度)──→ VLM(视觉输入)
                 └─ 领域模型逐像素分类 → 类别占比统计(文本)──→ VLM(证据输入)
                                                        ↓
                                    VLM 输出 JSON(presence 推理 + 语言组织)
                                    dominant/占比 ← 源 argmax(确定性,不由 VLM 重推)
```

- **感知层(grounding 源)**:实验室 DD-CMSE 融合模型(自有成果,Mamba 光谱-空间编码 + HSI 主导非对称融合;预测覆盖不足时回退 DINOv2+kNN)
- **推理层**:Qwen2.5-VL-7B 零样本,文本占比统计作为证据注入(证据必须进 VLM 的母语模态——文本数字,而非图像面板)
- **输出保证**:JSON 结构化(vLLM 约束解码可加)+ 事实层确定性计算双层防御

## 2. 关键结果(Trento,n=13 无重叠切片,全部零训练)

| 配置 | dominant acc | 集合 F1 | 逐类 acc | 占比 MAE |
|---|---|---|---|---|
| Qwen2.5-VL 零样本(无证据) | 0.077 | 0.436 | 0.679 | 45.5 |
| CLIP ViT-L/14 零样本 | 0.077 | 0.320 | 0.500 | 34.8 |
| DINOv2+kNN(无 VLM) | 0.462 | 0.561 | 0.487 | 27.0 |
| DD-CMSE 混合路由(无 VLM) | **0.769** | — | — | — |
| **完整系统(VLM+混合证据+确定性 dominant)** | **0.769** | **0.672** | **0.756** | **20.5** |

**主导类准确率相对零样本提升 10 倍(0.077→0.769)**;JSON 输出成功率 100%。

## 3. 实验发现(设计依据)

1. 零样本 VLM"能判有无、不能排大小"(dominant 7.7% 低于随机 16.7%)
2. grounding 证据必须以**文本数字**注入:图像化分类面板作为第 4 通道失败(dominant 归零)
3. 证据质量足够高时,VLM 与证据 argmax 完全一致(先验干扰消失)
4. 切片重叠会使 LOO 评测虚高(实测 +17 点),评测集必须无重叠
5. CLIP 对合成三联遥感图严重 OOD(F1 0.32)——开放词汇 ≠ 任意域零样本

## 4. 已知局限

- DD-CMSE 预测图仅覆盖标注区(整景 0-41%/tile),覆盖外回退 kNN(质量下降)
- n=13 样本量小,数字视为方法验证而非统计结论
- VLM presence 判定仍受小切片分辨率限制(80px)
- 零样本;未做 VLM 微调(架构上预留,见 train/qlora_sft.py 保险方案)

## 5. 部署

```bash
# vLLM OpenAI 兼容服务(4090 24G)
HF_HUB_OFFLINE=1 vllm serve /path/to/Qwen2.5-VL-7B-Instruct \
    --served-model-name qwen-vl --max-model-len 4096 --port 8000
# 客户端 demo(任意 OpenAI SDK 应用可接入)
python deploy/vllm_client_demo.py --base http://127.0.0.1:8000/v1
```

## 6. 数据与许可

- Trento 基准:公开(机载 HSI+LiDAR+标注);代码 MIT(拟)
- DD-CMSE 权重:实验室成果,未随本仓库分发(系统卡仅描述接口)

## 7. 引用

若使用本系统设计(分工式 grounding/文本证据注入/确定性事实层),请引用本仓库;DD-CMSE 方法详见对应论文(TIM 在审)。
