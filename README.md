# HSI-LiDAR-VLM:机载高光谱 + LiDAR 场景的视觉语言理解

> 感知(HSI/LiDAR)→ 理解(VLM)→ 执行(ROS2 无人机/机械臂)垂直故事线的"理解"层。
> Fine-tuned Qwen-VL for airborne hyperspectral + LiDAR co-registered scenes: scene QA, diagnosis and report generation.

## 这是什么

零样本驱动开源 VLM(Qwen-VL 系列)理解机载 HSI+LiDAR 共配准场景,输出地物/农情问答、诊断解读与管理建议;**事实层由确定性计算 grounding(类别统计/占比),VLM 只做语言组织,结果可控**。同时是博士课题(HSI+LiDAR 融合分类)的大模型延伸:已有融合模型的输出作为 VLM 的推理对象(Route C)。微调脚本保留为可选保险(train/),不作为主路线。

## 技术路线(VLM 只吃 RGB,三级接入)

| 路线 | 做法 | 状态 |
|---|---|---|
| **A 渲染接入** | HSI→假彩色/PCA 主成分图;LiDAR→CHM/DSM 高度图;共配准成 VLM 可读"场景图" | 本月主路线 |
| **C 推理层** | 已有 HSI+LiDAR 融合模型的输出(分类图/分割结果)→ VLM 做解读/问答/建议 | 本月主路线,与 A 合并 |
| **B 光谱适配器** | 1D 光谱编码器 + 投影层把真·光谱 token 注入 VLM(LLaVA 范式) | 论文线,后期,不占本月 |

## Pipeline

```
.mat (HSI cube + DSM + 分类图/样地)
  → scripts/render_scenes.py        # 渲染假彩色/PCA/高度图 + 空间切片 → scene tiles + manifest.json
  → scripts/build_instructions.py   # 分类统计 + QA 模板 → train/val JSONL(chat 格式)
  → train/qlora_sft.py 或 LLaMA-Factory  # QLoRA 微调 Qwen-VL(单张 4090)
  → eval + vLLM 部署 demo + HF 模型卡
```

## 数据(公开基准,可对外)

| 数据集 | 波段数 | 类别数 | 场景 | 定位 |
|---|---|---|---|---|
| Trento | 63 | 6 | 机载 166×600,田园-森林 | **主用(2026-11-27 已验证)**:三件套 HSI_Trento/Lidar_Trento/GT_Trento.mat,含 DSM 0-20m,标注率 30% |
| Houston 2013 | 144 | 15 | 城市 349×1905 | 备选;经典融合版(HSI.mat/LiDAR_1.mat/TR/TSLabel)暂未在本机找到 |
| MUUFL Gulfport | 72 | 11 | 校园 | 备选;原始文件暂未在本机找到 |

⚠️ 注意:`HSI-分割/Huston` 里的 Houston13.mat/Houston18.mat 是分割论文的 48 波段 7 类加工版(210×954,**无 DSM**),不适用于本项目的 HSI+LiDAR 叙事。

实测(2026-11-28):**tile=96/stride=48/min_valid=0.05 → 22 tiles(边缘残片过滤);163→63 QA(train 55 / val 8→3+全量模式)**;渲染/指令本机 CPU(conda env vpred)即可,VLM 推理在 AutoDL 4090。云环境:实例 root,/root/repo1(代码)+ /root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct(ModelScope 本地目录,加载必须 HF_HUB_OFFLINE=1,否则 transformers 5.19 连 hub 挂死);数据盘 /root/autodl-fs 另存有 Houston2013/Houston2018/MUUFL/Augsburg/Berlin/Pavia 全套基准(后续扩展评测用)。

切片策略:单场景 → 512×512 切片(步长 384,25% 重叠)→ 数百 tile;train/val 按**空间分块**划分防止泄漏。

## 快速开始

```bash
# 环境:租用 4090(如 AutoDL,PyTorch 2.x + CUDA 12.x 镜像)
pip install -r requirements.txt

# 1) 渲染场景图(CPU 即可,本地或云上;实测命令)
python -I scripts/render_scenes.py --hsi .../HSI_Trento.mat --dsm .../Lidar_Trento.mat --gt .../GT_Trento.mat --out data/tiles --tile 64 --stride 32

# 2) 构造指令数据
python -I scripts/build_instructions.py --manifest data/tiles/manifest.json --out data/instr

# 3) 推理冒烟(先证明环境通)
python -I -c "from transformers import AutoProcessor; p=AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct'); print('ok')"

# 4)(可选保险)QLoRA 微调:仅当零样本暴露可量化短板,或 JD 明确要求微调经历时
#    a. LLaMA-Factory:pip install llamafactory 后用 WebUI 或 yaml
#    b. 手写脚本:python -I train/qlora_sft.py --data data/instr/train.jsonl --max_samples 32 --max_steps 8
```

## 目录结构

```
scripts/   render_scenes.py(渲染+切片)  build_instructions.py(QA 构造)
train/     qlora_sft.py(QLoRA 训练)
data/      不入库:原始数据、切片、指令 JSONL(见 .gitignore)
```

## Roadmap(2026-12)

- [x] 仓库骨架 + README v1
- [x] 数据集 v1(tile=96/stride=48/min_valid=0.05 → 22 tiles:train 19 / val 3;64px 初版已废弃——三联图 192×64 像素太小,VLM 上采样 16 倍后无法辨识)
- [x] 云 4090 环境 + Qwen2.5-VL-7B 推理冒烟(AutoDL;ModelScope 内网下载 16GB/16min;transformers 5.19 + torch 2.8 cu128)
- [x] **v0.1 零样本基线(22 tiles 全量,30.5s 推理)**:
  | 指标 | 值 | 解读 |
  |---|---|---|
  | JSON 解析率 | **100%** | 结构化输出可靠 |
  | 逐类判定准确率 | **65.9%** | presence 判断可用但不准 |
  | 类别集合 F1 / 精度 / 召回 | 0.577 / 0.822 / 0.473 | 倾向保守(少报) |
  | 主导类准确率 | **9.1%** | 低于随机(16.7%)——**最大短板** |
  | 占比绝对误差 | 31.2pct | 量化能力弱 |
  - 已修复的失败模式:64px 时代 prompt 菜单回声(模型背诵全部 6 类,pct 恒答 30%)
  - **量化结论**:零样本 VLM "能判有无、不能排大小" → 支撑 repo① 两大后续:①事实层 grounding(用融合模型输出喂 VLM)②针对性微调空间(若走保险路线)
- [x] **骨干对比实验 v0.1(同一 Trento 评测集,2026-11-28)**:

  | 方法 | 输入 | 训练数据 | n | 逐类 acc | 集合 F1 | 主导类 acc | 占比 MAE |
  |---|---|---|---|---|---|---|---|
  | Qwen2.5-VL-7B 零样本 | 三联图 | 无 | 22 | 0.659 | 0.577 | 0.091 | 31.2 |
  | CLIP ViT-L/14 零样本 | 三联图 | 无 | 22 | 0.402 | 0.312 | 0.091 | 32.2 |
  | **DINOv2-base + kNN** | 假彩色面板 | 19 train tiles(无梯度) | 3* | 0.611 | **0.690** | **1.000** | **12.1** |

  \*DINOv2 只评 val 3 tiles:相邻 tile 50% 重叠,全量 LOO 会泄漏(下一步用无重叠空间划分扩样)。

  **核心发现(面试讲点)**:①零样本 VLM"能判有无、不能排大小"(主导类 9.1% 低于随机);②纯视觉密集特征 + 5-NN 探针在排序/量化上碾压 VLM 零样本(主导类 100% vs 9.1%,占比误差 12 vs 31);③CLIP 对三联遥感图严重 OOD(F1 仅 0.31),prompt 集成与遥感措辞是改进方向;④VLM 独有优势 = 语言接口 + 100% JSON 结构化。→ 实证支撑"密集特征当感知层、VLM 当推理层"的分工架构。
- [x] **Grounding 注入实验(治主导类 9.1% 短板,2026-11-28)**:

  | 证据注入方式 | 模式 | n | dominant acc | 占比 MAE | 集合 F1 | 逐类 acc |
  |---|---|---|---|---|---|---|
  | VLM 无证据(基线) | 全量 | 22 | 0.091 | 31.2 | 0.577 | 0.659 |
  | VLM + kNN 分类图(第4面板) | strict | 3 | **0.0** | 24.2 | 0.767 | 0.833 |
  | VLM + kNN 分类图 | loo | 22 | **0.0** | 30.0 | 0.523 | 0.599 |
  | kNN 单独(不过 VLM) | strict | 3 | **1.000** | 12.1 | 0.690 | 0.611 |
  | kNN 单独 | loo | 22 | **0.636** | 17.1 | 0.616 | 0.561 |
  | **VLM + 文本占比统计** | strict | 3 | **0.667** | 15.5 | **0.833** | **0.889** |
  | **VLM + 文本占比统计** | loo | 22 | **0.455** | 29.0 | 0.631 | **0.682** |

  (strict = bank 仅 train tiles,零泄漏;loo = 每tile留一bank,含 50% 重叠泄漏,如实标注)

  **三个发现(面试讲点)**:
  1. **图像化证据失败**——把 kNN 分类图当第 4 面板喂给 VLM,dominant 反而 0.0:VLM 读不出小面板上 muted 色块的比例占比,颜色-文字对照链路太长。**Grounding 证据必须注入 VLM 的母语模态(文本数字),不是像素**。
  2. **文本统计注入有效但被 VLM 拖累**——dominant 0.091→0.455(n=22)/0.667(strict),presence 全面最优;但 vlm_stats 的 dominant **低于 knn_only**(0.455<0.636):VLM 会用错误的图像先验覆盖正确的文本证据。
  3. **架构结论**:排序/量化类事实交给确定性计算(kNN 统计的 argmax),VLM 只负责组织语言与回答 open 类问题——即计划最初设计的"事实层确定性 grounding + VLM 推理层"。组合最优架构 = presence 取 VLM+stats(0.682/0.889),dominant 取 kNN 直接输出(0.636)。
- [x] **v0.2 干净集合定版(80px 无重叠切片,n=13,无泄漏,2026-11-28)**:

  | 方法 | dominant acc | 集合 F1 | 逐类 acc | 占比 MAE | JSON 率 |
  |---|---|---|---|---|---|
  | Qwen2.5-VL-7B 零样本 | 0.077 | 0.436 | 0.679 | 45.5 | 100% |
  | CLIP ViT-L/14 零样本 | 0.077 | 0.320 | 0.500 | 34.8 | — |
  | DINOv2+kNN(LOO) | 0.462 | 0.561 | 0.487 | **27.0** | — |
  | VLM + stats 文本证据 | 0.462 | **0.590** | 0.679 | 31.5 | 100% |
  | **组合架构(presence←VLM+stats,dominant←kNN argmax)** | **0.462** | **0.590** | 0.679 | **27.0** | 100% |

  **v0.2 结论**:①组合架构相对 VLM-only 全面提升(dominant 6 倍、占比误差 -40%、F1 +35%);②泄漏量化:同款 kNN 从泄漏集 0.636 → 干净集 0.462,重叠切片 LOO 膨胀约 +17 点——**评测集设计本身的教训**(v0.1 泄漏数字如实保留于 grounding_results 96px 备份作对照);③干净集上 vlm_stats 与 knn 的 dominant 打平、F1 更高,"VLM 拖累 stats"在无泄漏条件下不成立(小样本噪声 + 泄漏伪影);④组合上限受 kNN 主导类质量制约(0.462),提升需更好的密集分类器——**Route C(实验室融合模型作 grounding 源)的入口**。
- [x] **Route C 落地:实验室 DD-CMSE 融合模型作 grounding 源(2026-11-28)**:

  | grounding 源(13 tiles 无重叠) | 源单独 dominant | VLM+stats dominant | VLM+stats F1 | VLM+stats 逐类 acc | 占比 MAE |
  |---|---|---|---|---|---|
  | DINOv2+kNN(v0.2) | 0.462 | 0.462 | 0.590 | 0.679 | 27.0 |
  | **DD-CMSE 混合路由**(覆盖≥10% 用 DD,否则回退 kNN) | 0.769 | **0.769** | **0.672** | **0.756** | **20.5** |

  - DD-CMSE 全场景预测图复用自实验室训练产物(trento_dd_cmse_manifold,OA 99.15% 为其空间划分测试集口径);其预测图仅覆盖标注区(整景约 10-40%/tile),覆盖外自动回退 kNN——**混合路由 10/13 对**
  - **v0.2→Route C 提升**:dominant 0.462→**0.769**、F1 0.590→0.672、逐类 0.679→0.756、占比 MAE 27.0→20.5;且 VLM 与混合源 argmax 完全一致(证据质量足够高时,"VLM 覆盖正确证据"的问题自然消失)
  - **完整故事线定稿**:零样本 9.1% → kNN grounding 46.2% → 实验室融合模型 grounding **76.9%**(相对零样本 **8.4 倍**)——"自有领域模型作感知层 + VLM 作推理层"用一条完整的实验链闭环
- [x] **vLLM 部署 demo(2026-11-28,repo① 收尾)**:OpenAI 兼容服务(`vllm serve` + `--served-model-name qwen-vl`),13 tiles 全走标准 SDK 协议:**JSON 13/13、均值延迟 0.74s**(0.62-0.85),较 transformers 逐样本推理快约一倍;系统卡见 [MODEL_CARD.md](MODEL_CARD.md);客户端 `deploy/vllm_client_demo.py`(任意 OpenAI SDK 应用可接入——无人机/机械臂 Agent 的"理解层")。环境注:vLLM 最新版拉 torch 2.14+cu130,AutoDL 驱动 595.91(CUDA 13.2)兼容 ✓
- [x] **repo① 主体完成**:数据管线 → 零样本基线 → 骨干对比 → grounding 消融 → 泄漏自查 → Route C(dominant 8.4 倍提升)→ vLLM 部署 + 模型卡。剩余可选项:GitHub 推送(手动)、QLoRA 保险、Houston/MUUFL 多数据集扩展
- [x] **Route C 一体化服务(2026-11-28)**:`deploy/pipeline_service.py`(FastAPI :8010)把 **DD-CMSE 感知证据 + VLM 推理**打包为单一 API——`/analyze` 自动完成"查证据(DD 优先/kNN 回退)→ 组装 prompt → 调 vLLM(:8000)→ 结构化返回";`/compare` 有/无证据对照(实测 tile_0006:有证据"林地62%"✓,无证据"植被70%"✗);repo② Agent 与 repo④ 无人机接此端点而非裸 vLLM
- [x] **v0.3 Route C 扩展:检测 grounding(2026-11-28,已发表 ISPRS 的 SpecDETR × 自建 SPOD 基准)**:

  | 证据源(100 cubes SPOD 8 类点目标) | 类目 F1 | dominant acc | 计数 MAE | 计数容差命中率 |
  |---|---|---|---|---|
  | VLM 无证据 | 0.774 | 0.21 | 7.7 | 0.24 |
  | **VLM + SpecDETR 计数证据** | **0.859** | **0.45** | **4.0** | **0.65** |

  - SpecDETR(用户改进版)推理复现:bbox_mAP **0.737**(曾因 config-checkpoint 不匹配得 0,教训同 DD-CMSE:"改进实验的 checkpoint 必须配它自己的运行时 config")
  - 检测证据模板 = **计数型**("共N个目标:FG×3、MP×1...")替代占比模板;工程要点:mmcv._ext 缺失用 PEP 562 stub + torchvision nms 等价实现,torch 2.14 weights_only 新默认需 patch mmengine
  - **结论与分类线一致**:证据注入使 dominant 2.1 倍、计数误差减半;架构可插拔性在"分类+检测"双任务验证完毕
- [ ] (可选保险)QLoRA:仅当 v0 暴露可量化短板 —— **已满足(主导类 9.1%)**,待排期

## 姊妹仓库

检测路线(SRF-Net/SpecDETR 点目标检测 × VLM 计数证据)独立成仓:[SRF-VLM-grounding](https://github.com/xinyuestudent/SRF-VLM-grounding)。

## 复现说明

- **分类线(Route C)可端到端复现**:`data/` 内含全部输入产物(13 个 Trento tile、渲染脚本、DD-CMSE 全场景预测图切片、kNN/DD-CMSE 混合证据)与全部结果 json;按 Quick Start 顺序执行即可。
- **检测线(v0.3)需外部依赖**:SpecDETR 代码与 SPOD 数据来自公开仓库/基准(见 Grounding 注入实验一节);推理时**必须使用与 checkpoint 配对的运行时 config**(work_dirs 内 mmengine 落盘的那份)——默认 config 缺少 `multi_scale_fusion_neck` 会导致权重静默丢弃、mAP 归零(实测教训,详见 Roadmap v0.3)。
- 评测数字均可在 `data/*.json` 中逐条指认。

License:代码 MIT,数据遵循各基准原许可。

## 引用

若使用本系统的设计(分工式 grounding / 文本证据注入 / 确定性事实层),请引用本仓库;DD-CMSE 与 SpecDETR 方法分别见对应论文。
