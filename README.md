# MiniFlows —— 自研迷你深度学习框架 + CNN（课程综合设计）

> **MiniFlows（迷你流）**：一个纯 numpy 实现反向传播自动微分的迷你深度学习框架。
> 用它从零训练 MLP / CNN，完成线性回归、逻辑回归、鸢尾花分类、MNIST 手写数字识别
> 与 DonkeyCar 自动驾驶（模拟赛道），并与 PyTorch 做同结构基准对比。
>
> 仓库内**全中文注释**：每个模块文件头有说明块，每个类/函数有中文 docstring，
> 关键代码行有行内中文注释，方便课程答辩逐行讲解。
>
> **怎么读代码**：从 [`docs/阅读指南.md`](docs/阅读指南.md) 开始，
> 内含 4 条阅读路线（用框架 / 懂原理 / 复现审核 / 答辩速成）与 34 份单文件指南。

---

## 1. 项目简介与评分目标

| 课程要求 | 本项目实现 | 对应位置 |
|---|---|---|
| 1) 经典 CNN | PyTorch LeNet-5（同结构对照基准） | `pytorch_benchmark/` |
| 2) 自研框架 | 计算图 `Node` + 算子闭包反向传播 + `Sequential` + `Trainer` | `miniflows/` |
| 2) 用自研框架搭线性/逻辑回归 | 两个完整应用 | `applications/linear_regression.py`、`logistic_regression.py` |
| 3) 鸢尾花 + MNIST | MLP 93.33%；自研 CNN 92.85% | `applications/iris.py`、`applications/mnist.py` |
| 4) DonkeyCar 自动驾驶 | 合成赛道 → 转向角回归；演示 + 严格评测（5 种子/鲁棒性/多赛道闭环） | `applications/donkeycar.py`、`donkeycar_eval.py` |
| ★ 额外：DonkeyCar ViT 版本 | 自研 Vision Transformer（patch/注意力/LayerNorm），与 CNN 同协议对比 | `miniflows/transformer.py`、`applications/donkeycar_vit.py` |
| ★ 额外：DonkeyCar ResNet 版本 | 自研 BasicBlock+GroupNorm，同协议三方对比 | `miniflows/resnet.py`、`applications/donkeycar_resnet.py` |
| ★ **Web 实时看板 + 预测服务** | SSE 实时推送损失/权重/梯度/热图；`/predict` 部署接口 | `miniflows/webui.py`、`applications/mnist_web.py` |
| ★ **经典 CNN（VGG/MobileNet）** | 深度可分离卷积 + VGG11 风格 + MobileNetV1 | `miniflows/classic_cnn.py` |
| ★ **跨框架资源对比** | 训练时间/吞吐/RSS/FLOPs/延迟 vs PyTorch | `pytorch_benchmark/compare_resources.py`、`miniflows/profiler.py` |
| ★ 额外：调参与消融 | 数据增强 / 优化器 / 闭环后处理三组实验与讨论 | `experiments/tune_donkeycar.py` |
| 5) 需求/可行性/详细设计/实验报告 | 四份中文文档 + 审核分工 | `docs/` |
| ★ 扩展① 计算图可视化 | 纯 matplotlib 分层 DAG（不依赖 graphviz） | `miniflows/visualization.py`、`experiments/exp1_graph_viz.py` |
| ★ 扩展② 自动求导 + 梯度检验 | 中心差分 vs 解析梯度，17 项全部通过 | `miniflows/autodiff.py`、`experiments/exp2_grad_check.py` |
| ★ 扩展③ 异常训练分析 | 过拟合 / 梯度消失 / 梯度爆炸 / 学习率震荡 | `experiments/exp3_training_analysis.py` |
| ★ 扩展④ 数据预处理模块 | 标准化 / one-hot / 分层划分 / MNIST 加载 / 平移增强 | `miniflows/data.py`、`experiments/exp4_preprocess_demo.py` |
| ★ 扩展⑤ 框架优化功能 | 动量、Dropout、L2、早停、学习率调度、模型持久化 | `miniflows/utils.py`、`experiments/exp5_optimizations.py` |
| 工程质量 | API 契约 + 六套单元测试 + 全中文注释 | `docs/API契约.md`、`tests/` |
| ★ 团队分工 | 6 人：王加轩 20%（组长/A）、蔡煦嘉 20%（E）、张奕驰 15%（B）、袁子君 15%（C）、周康文 15%（D）、余航 15%（F） | `docs/审核分工.md` |

**设计理念**：仿 Keras 的极简用法——`Sequential([...])` 搭网络、
`Trainer(model, loss, optim).train(X, y)` 训练，建图、反向传播、模式切换全部自动完成。

### 实测结果（CPU，2026-11）

| 任务 | 指标 | 结果 |
|---|---|---|
| 梯度检验（exp2 17 项 / 单测 34 项） | 最大相对误差 | **1.36e-7 / 2.98e-9**（均 <1e-5） |
| 线性回归 | 学到的 w / b | 2.9899 / 2.0444（真值 3 / 2） |
| 逻辑回归 | 测试准确率 | **100.00%** |
| 鸢尾花 MLP | 测试准确率 | **93.33%** |
| MNIST（MiniFlows） | 测试准确率 | **92.85%**（8000 样本，3 轮，10.9 s） |
| MNIST（PyTorch） | 测试准确率 | 93.05%（同结构、同数据、同超参，1.4 s） |
| DonkeyCar（演示） | 测试 MAE | 0.0446（测试集兼作验证，偏乐观） |
| DonkeyCar（严格评测） | 5 种子测试 MAE | **0.0534±0.0069**；同分布闭环 100%、极端赛道 0%、噪声闭环 100%；单帧约 0.5 ms |
| DonkeyCar ViT | 5 种子测试 MAE | **0.0520±0.0051**（CNN 0.0534，差异在噪声内）；参数量 44,353；单帧 6.88 ms |
| DonkeyCar ResNet | 5 种子测试 MAE | **0.0308±0.0045**（明显优于 CNN/ViT）；参数量 44,337；单帧 8.67 ms |
| DonkeyCar 调参（增强） | 干净 MAE | 0.0572 → **0.0453**（2 种子）；最差扰动 0.1568 → 0.0981 |
| Web 看板（MNIST，2500 样本 3 轮） | 实时指标 | 验证准确率 **83.27%**；权重分布/梯度范数/遮挡热图实时可视 |
| 跨框架资源（LeNet，3000 样本 1 轮） | 训练/推理 | 参数 44,426 完全一致；训练 **2.6×**、推理 **2.1×** 慢于 PyTorch（单线程） |
| 保存/加载往返 | 预测最大差 | **0.0** |

---

## 2. 目录结构

```
综设CNN/
├── README.md                        # 本文件（项目主页）
├── requirements.txt                 # 依赖清单
├── common_setup.py                  # 公共环境初始化（UTF-8/种子/中文字体/Agg）
├── web_app.py                       # Web Studio 快捷启动入口（python web_app.py --port 8000）
├── docs/
│   ├── API契约.md                   # 全体模块的唯一接口规范 v1.0
│   ├── 需求分析与可行性分析.md       # 文档①
│   ├── 详细设计.md                  # 文档②（架构/算法/测试）
│   ├── 实验报告.md                  # 文档③（结果汇总，内嵌图片）
│   ├── 开发历程.md                  # 文档④（3 个月开发时间线/41 提交/贡献统计）
│   ├── 阅读指南.md                  # 总纲：阅读顺序、依赖图、34 份指南索引
│   ├── guide/                       # 每个代码文件一份阅读指南（34 份）
│   └── 审核分工.md                  # 六人审核分工、任务卡与通过标准
├── miniflows/                       # ===== 自研框架本体（纯 numpy）=====
│   ├── __init__.py                  # 顶层 API 导出（Sequential/Trainer/Adam/...）
│   ├── graph.py                     # Node 节点 / 拓扑排序 / backward（核心）
│   ├── ops.py                       # 算子：matmul / im2col 卷积 / 池化 / 激活 / 归约
│   ├── layers.py                    # Linear / Conv2D / Dropout / Sequential 容器
│   ├── losses.py                    # MSE / BCEWithLogits / CrossEntropy / L2 正则
│   ├── optim.py                     # MBGD(+momentum) / Adam
│   ├── autodiff.py                  # 数值梯度检验工具（扩展②）
│   ├── data.py                      # 预处理与增强（扩展④）
│   ├── visualization.py             # 计算图可视化 + 训练曲线（扩展①）
│   ├── trainer.py                   # Keras 风格训练器（history / callbacks）
│   ├── utils.py                     # 早停 / 学习率调度 / 模型存取（扩展⑤）
│   ├── transformer.py               # ViT：LayerNorm/GELU/MHSA/TransformerBlock/PatchEmbedding
│   ├── resnet.py                    # ResNet：GroupNorm/BasicBlock/ResNetRegressor
│   ├── classic_cnn.py               # VGG11 / MobileNetV1 / 深度可分离卷积
│   ├── profiler.py                  # 参数量 / FLOPs / 延迟 / 激活内存
│   └── webui.py                     # Web 实时看板（SSE）+ 预测服务
├── experiments/                     # ===== 五大扩展项演示 =====
│   ├── exp1_graph_viz.py            # 扩展①：计算图可视化
│   ├── exp2_grad_check.py           # 扩展②：梯度数值检验
│   ├── exp3_training_analysis.py    # 扩展③：异常训练分析
│   ├── exp4_preprocess_demo.py      # 扩展④：预处理与增强
│   ├── exp5_optimizations.py        # 扩展⑤：框架优化功能
│   └── tune_donkeycar.py            # DonkeyCar 调参：增强/优化器/闭环后处理
├── applications/                    # ===== 应用任务 =====
│   ├── linear_regression.py         # 线性回归（MBGD vs Adam）
│   ├── logistic_regression.py       # 逻辑回归（BCEWithLogits）
│   ├── iris.py                      # 鸢尾花：Softmax 回归 vs 两层 MLP
│   ├── mnist.py                     # MNIST：自研 LeNet 风格 CNN
│   ├── donkeycar.py                 # DonkeyCar：合成赛道 → 转向角 + 闭环仿真
│   ├── donkeycar_eval.py            # DonkeyCar 严格评测（5 种子/鲁棒性/多赛道闭环）
│   ├── donkeycar_vit.py             # DonkeyCar ViT 版本（同协议对比 + 注意力可视化）
│   ├── donkeycar_resnet.py          # DonkeyCar ResNet 版本（同协议三方对比）
│   ├── mnist_web.py                 # MNIST 训练 + Web 看板 + /predict 部署
│   ├── web_studio.py                # Web Studio：全功能交互式工作台（训练/推理/实验室/历史/对比）
│   └── web_studio_ui.html           # Web Studio 前端（零 CDN 自包含，改界面免重启）
├── pytorch_benchmark/
│   ├── lenet5.py                    # PyTorch 版 LeNet-5（与自研结构一致）
│   ├── train_lenet.py               # 同数据同超参训练 + 自动对比表
│   └── compare_resources.py         # 训练时间/内存/FLOPs/延迟跨框架对比
├── tests/
│   ├── test_core.py                 # 框架核心测试（梯度检验/训练/CNN）
│   ├── test_infra.py                # 基础设施测试（数据/工具/保存加载）
│   ├── test_transformer.py          # ViT 组件测试（新算子/注意力/LayerNorm/全参数梯度）
│   ├── test_resnet.py               # ResNet 组件测试（GroupNorm/残差/全参数梯度/保存加载）
│   ├── test_models.py               # 分组卷积/VGG/MobileNet/FLOPs 口径
│   ├── test_webui.py                # Web 看板与 /predict 接口测试
│   └── test_web_studio.py           # Web Studio 端到端测试（12 组：训练/扰动/历史/报告）
├── outputs/                         # 所有实验产物（图片/报告/模型）
│   ├── exp1/  exp2/  exp3/  exp4/  exp5/
│   ├── linear_regression/  logistic_regression/  iris/
│   ├── mnist/  pytorch_benchmark/  donkeycar/  donkeycar_vit/  donkeycar_resnet/  tuning/  web/
│   └── web_studio/                  # Web Studio 产物（runs.json 运行历史 / 权重 / 计算图）
└── data/                            # 数据集缓存（自动创建，已加入 .gitignore）
    └── mnist/                       # MNIST idx.gz 缓存（首次运行自动下载）
```

---

## 3. 环境安装

**Python 3.10+（Windows / Linux 均可）**，推荐先建虚拟环境：

```bash
python -m venv .venv
# Windows 激活
.venv\Scripts\activate
# 安装依赖（核心框架只需 numpy + matplotlib，其余为数据/对比实验服务）
pip install -r requirements.txt
```

| 包 | 必需性 | 用途 |
|---|---|---|
| numpy | 必需 | 框架核心（计算图 / 反向传播全部基于 numpy） |
| matplotlib | 必需 | 计算图可视化与训练曲线 |
| scikit-learn | 推荐 | 鸢尾花数据集首选来源（有降级方案） |
| torchvision | 可选 | MNIST 下载首选来源（有 urllib 镜像降级） |
| torch | 可选 | 仅 PyTorch 对比实验需要 |

> 即便只有 numpy + matplotlib，框架与全部演示仍可运行
> （iris / MNIST 加载均有三级降级方案，见 FAQ）。

---

## 4. 快速开始

所有命令**均在项目根目录执行**。首次运行会自动下载数据并缓存到 `data/`。

### 4.1 单元测试（约 5 秒）

```bash
python tests/test_core.py         # 核心框架：算子形状、梯度检验、MLP/CNN 训练
python tests/test_infra.py        # 基础设施：数据缩放、划分、DataLoader、早停、保存加载
python tests/test_transformer.py  # ViT：GELU/concat/broadcast/select 梯度、注意力、LayerNorm
python tests/test_resnet.py       # ResNet：GroupNorm、残差、全参数梯度、保存加载
python tests/test_models.py       # 分组卷积/深度卷积/VGG/MobileNet/FLOPs 口径
python tests/test_webui.py        # Web 看板接口：/health、/api/*、/predict
```

预期末尾分别输出 `✓ 核心框架全部测试通过`、`结果: 9/9 通过` 与
`✓ Transformer 全部测试通过`。

### 4.2 五个扩展实验（全部约 3~5 分钟）

```bash
python experiments/exp1_graph_viz.py          # ① 计算图可视化（约 5 秒）
python experiments/exp2_grad_check.py         # ② 梯度检验（约 30 秒）
python experiments/exp3_training_analysis.py  # ③ 异常训练分析（约 2~3 分钟）
python experiments/exp4_preprocess_demo.py    # ④ 预处理演示（首次含 MNIST 下载约 12MB）
python experiments/exp5_optimizations.py      # ⑤ 框架优化功能（约 1~2 分钟）
```

产物全部落在 `outputs/exp1` ~ `outputs/exp5`，其中 exp2/exp3/exp4/exp5 自动生成
中文 Markdown 结论报告。

### 4.3 应用任务

```bash
python applications/linear_regression.py       # 学 w≈3, b≈2（约 2 秒）
python applications/logistic_regression.py     # 二分类，测试准确率 100%（约 3 秒）
python applications/iris.py                    # MLP 测试准确率 93.33%（约 5 秒）
python applications/mnist.py                   # 自研 CNN，92.85%（约 15 秒；--full 为全量）
python applications/donkeycar.py               # 演示：转向角 MAE 0.0446（约 1 分钟）
python applications/donkeycar_eval.py          # 严格评测：5 种子/鲁棒性/多赛道（约 3~5 分钟）
python applications/donkeycar_eval.py --quick  # 严格评测快速自检（约 30 秒）
python applications/donkeycar_vit.py           # ViT 版本（5 种子，约 6~10 分钟）
python applications/donkeycar_vit.py --quick   # ViT 快速自检（约 1 分钟）
python applications/donkeycar_resnet.py        # ResNet 版本（5 种子，约 10~15 分钟）
python applications/donkeycar_resnet.py --quick # ResNet 快速自检（约 2 分钟）
python experiments/tune_donkeycar.py           # 增强/优化器/闭环后处理调参（约 10~15 分钟）
python applications/mnist_web.py               # 打开 http://127.0.0.1:8000/ 实时看板
python pytorch_benchmark/compare_resources.py  # 跨框架资源对比
```

### 4.4 PyTorch 同结构对比

```bash
python pytorch_benchmark/train_lenet.py        # 读取 outputs/mnist/mnist_result.json
```

输出自研 vs PyTorch 对比表（准确率/参数量/耗时），并保存到
`outputs/pytorch_benchmark/对比结果.md`。如未先运行 `applications/mnist.py`，
脚本会给出中文提示。

### 4.5 DonkeyCar 严格评测

```bash
python applications/donkeycar_eval.py          # 完整（5 种子，约 3~5 分钟）
python applications/donkeycar_eval.py --quick  # 快速自检（约 30 秒）
```

协议：900 条合成赛道图，按 **70%/15%/15%** 切分训练/验证/测试；
测试集全程不参与训练、早停或模型选择；重复 5 个随机种子。

主要结果（详见 `outputs/donkeycar/测试报告.md`）：

| 测试 | 结果 |
|---|---|
| 开环测试（675 条留出样本） | MAE **0.0534±0.0069**，R² 0.973，直行基线 MAE 0.3575 |
| 同分布闭环（6 赛道 × 5 模型） | 成功率 **100%**，最大偏差均值 2.90 px（半宽 10 px） |
| 分布外闭环（更弯/更短） | 成功率 **100%**，最大偏差均值 5.75 px |
| 极端闭环（A=18~22px、λ=160~190px、速度 3.0） | 成功率 **0%**，最大偏差均值 20.69 px（暴露控制极限） |
| 噪声闭环（σ=0.05） | 成功率 **100%** |
| 不转向开环 | 成功率 **0%**（对照组） |
| 单帧推理 / 保存加载 | 约 0.5 ms（≈2000 FPS） / max_diff = 0 |

鲁棒性（开环 MAE）：干净 0.0534；σ=0.05 噪声 0.0797；亮度 +0.2 0.1331；
对比度×0.7 0.1484（最差）；模糊 3×3 0.1408；底部遮挡 0.0885。

### 4.6 DonkeyCar ViT 版本

```bash
python applications/donkeycar_vit.py           # 完整（5 种子，约 6~10 分钟）
python applications/donkeycar_vit.py --quick   # 快速自检（约 1 分钟）
```

ViT-Tiny：patch=8、dim=48、depth=2、heads=4，参数量 **44,353**（CNN 38,369），
同协议（900 样本、70/15/15、5 种子、12 轮）结果：

| 指标 | ViT | CNN | 说明 |
|---|---|---|---|
| 开环 MAE | **0.0520±0.0051** | 0.0534±0.0069 | 差值小于标准差，同一水平 |
| R² | 0.974 | 0.973 | 基本一致 |
| 同分布闭环 | 100%（4.29px） | 100%（2.90px） | ViT 横向偏差更大 |
| 分布外闭环 | 100%（7.06px） | 100%（5.75px） | ViT 跟踪更松 |
| 极端闭环 | 0%（25.72px） | 0%（20.69px） | 都失效 |
| 单帧推理 | 6.88 ms（145 FPS） | 约 0.5 ms | ViT 慢约 14 倍 |
| 训练/模型 | 52.1 s | 5.4 s | ViT 慢约 10 倍 |

**关键发现**：ViT 在干净测试集上与 CNN 持平，但对亮度/对比度/遮挡明显更敏感
（底部遮挡 MAE 0.5354 vs 0.0885，约 6 倍；亮度 -0.2 为 0.5385 vs 0.0824）。
注意力图显示 [CLS] 主要关注道路边界/中心 patch，但缺少卷积的局部性先验。
详见 `outputs/donkeycar_vit/测试报告.md`。

### 4.7 DonkeyCar ResNet 版本

```bash
python applications/donkeycar_resnet.py          # 完整（5 种子，约 10~15 分钟）
python applications/donkeycar_resnet.py --quick  # 快速自检（约 2 分钟）
```

BasicBlock（两个 3×3 卷积 + 残差）+ GroupNorm；参数量 **44,337**，与 CNN/ViT
基本对齐。同协议（900 样本、70/15/15、5 种子、12 轮）结果：

| 指标 | ResNet | CNN | ViT |
|---|---|---|---|
| 开环 MAE | **0.0308±0.0045** | 0.0534±0.0069 | 0.0520±0.0051 |
| R² | **0.991** | 0.973 | 0.974 |
| 同分布闭环最大偏差 | **2.62px** | 2.90px | 4.29px |
| 分布外闭环最大偏差 | 5.84px | 5.75px | 7.06px |
| 噪声闭环（σ=0.05） | **3.37px** | 4.01px | 4.00px |
| 极端闭环成功率 | 0% | 0% | 0% |
| 训练/模型 | 115.1s | 5.4s | 52.1s |
| 单帧推理 | 8.67ms | 约 0.5ms | 6.88ms |

鲁棒性（开环 MAE）：亮度 -0.2 为 **0.0473**（CNN 0.0824 / ViT 0.5385）；
底部遮挡 **0.0706**（CNN 0.0885 / ViT 0.5354）；对比度 ×1.3 为 **0.0386**
（CNN 0.1128 / ViT 0.4386）。

**结论**：ResNet 在干净精度、鲁棒性、同分布/噪声闭环上优于 CNN/ViT（分布外闭环与 CNN 基本持平），代价是训练慢
（约 21 倍于 CNN）和推理慢（约 17 倍）。用 GroupNorm 替代 BatchNorm 是为了
无 running stats、保存/加载可逐位复现；这不是标准 ResNet-18 的完整复刻。
详见 `outputs/donkeycar_resnet/测试报告.md`。

### 4.8 DonkeyCar 调参与消融

```bash
python experiments/tune_donkeycar.py    # 增强 / 优化器 / 闭环后处理（约 10~15 分钟）
```

受 CPU 时间限制：增强 2 种子×10 轮；超参 2 种子×6 轮；闭环复用 baseline 模型。
**只作方向性判断，不宣称统计显著。**

| 实验 | 结果 |
|---|---|
| A 数据增强（3×：光度+平移） | 干净 MAE **0.0572→0.0453**；最差扰动 **0.1568→0.0981**；训练时间约 2 倍 |
| B 优化器（6 轮） | lr=3e-3 **0.0432**；lr=1e-3 0.0706；+L2 0.0695；batch=64 0.0795；lr=3e-4 0.0878 |
| C 闭环 EMA α=0.3 | 同分布最大偏差 **3.45→3.09px**；分布外 **6.32→5.03px**；极端反而 18.37→24.84px |
| C 转向速率限制 0.2 | 同分布 3.39px（几乎无改善） |

**讨论**：增强在本轮同时提升干净精度与鲁棒性，是性价比最高的改动；lr=3e-3 在
6 轮短程最快，但 12 轮长训仍建议从 1e-3 起步；EMA 对分布内有效，但会引入滞后，
极端赛道反而更差。完整表格见 `outputs/tuning/调参报告.md`。

### 4.9 Web 端实时训练看板与预测服务

```bash
python applications/mnist_web.py                    # LeNet + 看板 + /predict（约 20 秒）
python applications/mnist_web.py --model vgg11 --width 0.5   # 换成 VGG11 风格
python applications/mnist_web.py --model mobilenet --width 0.25
python applications/mnist_web.py --load             # 只部署已保存模型，不训练
```

浏览器打开 `http://127.0.0.1:8000/`，训练过程中实时刷新：

| 面板 | 内容 | 实现 |
|---|---|---|
| 指标卡 | 训练/验证损失、验证指标、学习率 | SSE 推送 `history` |
| 损失曲线 | batch 级细线 + epoch 圆点，对数纵轴 | Canvas 绘制，x 轴按 batch 位置对齐 |
| 权重分布 | 逐层直方图（可选层）+ 均值/标准差/L2 | 读参数 `data` 做 30-bin 直方图 |
| 梯度范数 | 每层 W 的 L2，按需重算（缓存 2s） | 对样本重新 forward+backward |
| 遮挡热图 | 8×8 遮挡后输出变化 | `/api/heatmap` 逐块遮挡 |

预测服务（部署接口）：

```bash
curl -X POST http://127.0.0.1:8000/predict      -H "Content-Type: application/json"      -d "{\"image\": [[0.0, 0.3, ...], ...]}"
# -> {"task":"classification","pred":7,"label":"7","probs":[...],"latency_ms":0.4}
```

实现说明：纯标准库 `http.server` + SSE，无 Flask/FastAPI、无前端构建；
只监听 `127.0.0.1`；接口测试见 `tests/test_webui.py`（6 项全通过）。

### 4.10 MiniFlows Web Studio（全功能交互式工作台）

```bash
python web_app.py                      # 启动（等价于 python applications/web_studio.py）
python web_app.py --port 8080          # 换端口
```

浏览器打开 `http://127.0.0.1:8000/`。零第三方 Web 依赖：仅 Python 标准库
`http.server` + SSE + 自包含 Canvas 前端，前端文件 `applications/web_studio_ui.html`
每次请求实时读取，**改界面无需重启服务**。

五个页面：

| 页面 | 能力 |
|---|---|
| 一键训练 | 5 类任务 × 5 种架构；可调优化器 / 学习率 / 轮数 / batch / 早停 / 学习率衰减 / 全局梯度裁剪 / L2 正则 / 动量 / 特征缩放 / 3× 数据增强；SSE 实时推送损失、准确率或 MAE、学习率、各层权重直方图与梯度 L2 范数、任务专属预览（拟合线 / 决策边界 / 混淆矩阵 / 预测散点） |
| 推理与仿真 | MNIST 28×28 手写画板（实时类别概率 + 8×8 遮挡热图）；DonkeyCar 赛道渲染 + 11 项视觉扰动 + 转向角仪表盘；**11 项扰动鲁棒性一键扫描**（输出各扰动 MAE 与最差项排名）；闭环驾驶仿真（模型闭环 vs 不转向开环轨迹对比） |
| 原理实验室 | ① 计算图自动绘制（MLP / 共享分支 DAG / ResNet BasicBlock）② 17 项算子数值梯度检验 ③ 四类异常训练与修复实时对照 ④ 特征标准化无泄露对照 |
| 运行历史 | **每次训练自动落盘**（配置 + 曲线 + 指标），支持多轮曲线叠加对比与明细表逐条删除；**一键导出实验报告** |
| 对比总览 | 三架构同协议评测表、PyTorch 资源对比（每项指标独立标尺）、11 项扰动鲁棒性对比、闭环偏差对比 |

接口一览：

```bash
curl http://127.0.0.1:8000/api/snapshot          # 训练状态快照
curl http://127.0.0.1:8000/api/runs              # 训练运行历史（多曲线对比数据）
curl http://127.0.0.1:8000/api/report.md          # 实验报告（Markdown）
curl -O http://127.0.0.1:8000/api/report.zip      # 实验报告（Markdown + charts/*.png）

curl -X POST http://127.0.0.1:8000/api/train/start \
     -H "Content-Type: application/json" \
     -d '{"task":"donkeycar","arch":"resnet_gn","epochs":6,"lr":0.001}'
curl -X POST http://127.0.0.1:8000/api/donkeycar/robustness -d '{}' -H "Content-Type: application/json"
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"image\": [[0.0, 0.3, ...], ...]}"
```

产物落盘：`outputs/web_studio/`（`runs.json` 运行历史、`*.npz` 保存的权重、
`*.meta.json` 元信息、`graph_*.png` 计算图）。

端到端测试（12 组，含扰动回归、形状校验、历史记录、报告导出）：

```bash
python tests/test_web_studio.py
```

### 4.11 经典 CNN 与跨框架资源对比

```bash
python pytorch_benchmark/compare_resources.py --samples 3000 --epochs 1
```

| 指标 | MiniFlows | PyTorch | 比值 |
|---|---|---|---|
| 参数量 | 44,426 | 44,426 | 1.000× |
| FLOPs（统一公式） | 0.57 M | 0.57 M | 1.000× |
| 训练时间（1 轮） | 2.27 s | 0.87 s | **2.6×** |
| 吞吐 | 1321 样本/s | 3456 样本/s | 0.38× |
| 单帧推理 | 0.96 ms | 0.46 ms | **2.1×** |
| 测试准确率 | 0.718 | 0.725 | — |

模型库（`miniflows/classic_cnn.py`）：

| 模型 | 参数量（64×64） | FLOPs | 说明 |
|---|---|---|---|
| VGG11 风格（width=1.0） | 208,865 | 51.7 M | 5 个卷积块 + 全局平均池化 |
| MobileNetV1（width=0.25） | 215,921 | 23.4 M | 深度可分离卷积，FLOPs 约为 VGG 的 45% |
| ResNet（DonkeyCar） | 44,337 | 13.9 M | BasicBlock + GroupNorm |

`miniflows/profiler.py` 统一给出口径：`count_params` / `count_flops`
（2×MACs，卷积按组内实际通道数算）/ `measure_latency` / `measure_activation_bytes`。

---

## 5. 五大扩展项与评分标准对照

| 扩展项 | 功能 | 演示命令 | 产物 | 自评要点 |
|---|---|---|---|---|
| ① 计算图可视化 | 拓扑深度分层 + 节点框（算子/形状）+ 有向箭头 + 语义配色 | `python experiments/exp1_graph_viz.py` | `outputs/exp1/*.png` | 手算表达式图 + 完整 MLP 图 |
| ② 梯度检验 | 中心差分数值梯度 vs 解析梯度，逐元素相对误差 | `python experiments/exp2_grad_check.py` | `outputs/exp2/梯度检验报告.md` | 17 项全部 <1e-5，最大 1.36e-7 |
| ③ 训练分析 | 过拟合/梯度消失/爆炸/学习率震荡，各带对照与成因 | `python experiments/exp3_training_analysis.py` | `outputs/exp3/分析结论.md` | 四段式中文分析 + 四张图 |
| ④ 数据预处理 | z-score/MinMax、one-hot、分层划分、MNIST、平移增强 | `python experiments/exp4_preprocess_demo.py` | `outputs/exp4/*.png` + 结论 md | 前后对比图 + 量化统计 |
| ⑤ 框架优化功能 | 动量、Adam、Dropout、L2、早停、学习率调度、模型持久化 | `python experiments/exp5_optimizations.py` | `outputs/exp5/*.png` + 结论 md | 每项对照实验 + 保存/加载 max_diff=0 |

---

## 6. MiniFlows API 速查表

### 6.1 搭网络 + 训练（Keras 风格）

```python
from miniflows import (Sequential, Linear, ReLU, Dropout,
                       CrossEntropyLoss, l2_penalty, Adam, Trainer)
from miniflows.utils import EarlyStopping, LRScheduler

model = Sequential(
    Linear(4, 16, name="fc1"), ReLU(),
    Dropout(p=0.5),                 # 训练期随机失活，评估自动关闭
    Linear(16, 3, name="fc2"),
)
opt = Adam(model.params(), lr=1e-3)
es = EarlyStopping(patience=8)                       # 连续 8 轮无改善即停
lr_sched = LRScheduler(opt, mode="plateau", patience=3)

trainer = Trainer(model, CrossEntropyLoss(), opt,
                  task="classification", seed=42)
history = trainer.train(
    X_train, y_train, X_val, y_val,
    epochs=100, batch_size=32,
    callbacks=[
        lambda s: es(s["val_loss"]),                              # 早停回调
        lambda s: lr_sched.step(val_loss=s["val_loss"]) or False,  # 调度回调
    ],
    l2_fn=lambda: l2_penalty(model, 1e-4),       # L2 正则（零参可调用）
    verbose=True,
)
acc = trainer.evaluate(X_test, y_test)[1]            # (平均损失, 准确率)
pred = trainer.predict_classes(X_test)               # argmax 类别
```

### 6.2 计算图与自动微分

```python
from miniflows import param
a, b, c = param(2.0, name="a"), param(3.0, name="b"), param(1.0, name="c")
z = (a + b) * (b + c)          # 运算符重载自动建图
z.backward()                   # 拓扑排序逆序执行 _backward
print(a.grad, b.grad, c.grad)  # 4.0 9.0 5.0（与手算一致）
```

### 6.3 数据加载与预处理

```python
from miniflows.data import (load_iris, load_mnist_arrays, train_test_split,
                            standard_scale, apply_scale, one_hot,
                            DataLoader, random_shift_images)

X, y, names = load_iris()                          # sklearn -> 本地缓存 -> 合成 三级降级
X_tr, y_tr, X_te, y_te = train_test_split(X, y, test_size=0.3,
                                          stratify=y, seed=0)  # 分层抽样
X_tr_s, scaler = standard_scale(X_tr)              # 只用训练集统计量
X_te_s = apply_scale(X_te, scaler)                 # 防数据泄露
loader = DataLoader(X_tr_s, y_tr, batch_size=32, shuffle=True, seed=0)

Xtr, ytr, Xte, yte = load_mnist_arrays(subset_train=8000, subset_test=2000)
Xtr_aug = random_shift_images(Xtr, max_shift=2, seed=0)        # ±2 像素平移增强
```

### 6.4 计算图可视化与画图

```python
from miniflows.visualization import (draw_computation_graph, plot_loss_curve,
                                     plot_lines, plot_images_grid)
logits = model(X); loss = CrossEntropyLoss()(logits, y)
draw_computation_graph(loss, "outputs/graph.png", title="MLP 计算图")  # 纯 matplotlib
plot_loss_curve(history, "outputs/curve.png")                      # loss 左轴 acc 右轴
plot_images_grid(Xte[:8], titles=[f"标签 {v}" for v in yte[:8]],
                 path="outputs/mnist_grid.png")                    # 图像网格
```

### 6.5 模型持久化与梯度检验

```python
from miniflows.utils import save_model, load_model, count_params
from miniflows.autodiff import gradient_check, check_model_gradients

save_model(model, "outputs/model.npz")             # np.savez: 参数名 -> 数组
load_model(model, "outputs/model.npz")             # 按名对号入座原地加载
print(count_params(model))                         # 参数总量

report = check_model_gradients(model, X[:8], CrossEntropyLoss(), y=y[:8])
print(report["passed"], report["max_rel_error"])   # 全参数数值梯度检验
```

---

## 7. 常见问题 FAQ

**Q1：图中中文标题显示成方块"口口"？**
A：脚本开头务必调用 `common_setup.init_env()`（会设置微软雅黑/黑体字体）。
若直接使用 `miniflows.visualization`，其画图函数内置了字体兜底。Linux 服务器
需安装中文字体（如 `fonts-noto-cjk`）。

**Q2：Windows 控制台中文输出乱码或报 UnicodeEncodeError？**
A：每个脚本开头的"标准初始化头"已强制 `sys.stdout.reconfigure(encoding='utf-8')`；
也可先执行 `chcp 65001` 把控制台切到 UTF-8 代码页。

**Q3：MNIST 下载失败怎么办？**
A：三级方案：
1. 保持网络重试（首选 torchvision，失败后自动改用镜像
   `https://ossci-datasets.s3.amazonaws.com/mnist/` 下载 4 个 idx.gz，约 11MB）；
2. 手动下载 `train-images-idx3-ubyte.gz` 等 4 个文件放入 `data/mnist/`；
3. 仍失败会抛出带中文指引的 `RuntimeError`——鸢尾花相关实验不受影响。

**Q4：鸢尾花数据加载报 sklearn 相关错误？**
A：`load_iris()` 会自动降级：sklearn → 本地缓存 → 合成高斯团簇数据
（控制台打印警告），实验流程永不中断。

**Q5：训练太慢？**
A：MNIST 默认已使用类别均衡子集（8000/2000）与 3 轮训练，实测约 11 秒；
如需更高精度可运行 `python applications/mnist.py --full`（60000/10000，5 轮）。

**Q6：如何复现实验结果？**
A：全局种子由 `init_env(seed=42)` 统一固定；`Trainer(seed=...)` 控制 DataLoader
乱序；`save_model/load_model` 支持参数落盘，往返后预测逐位一致（见扩展⑤ e 小节）。

**Q7：为什么 `np.ones((2,2)) - node` 能正常工作？**
A：`Node` 声明了 `__array_priority__ = 1000`，numpy 会放弃逐元素处理，
改为调用 `Node.__rsub__`，从而得到正确的计算图节点而不是 object 数组。

**Q8：为什么 BCE / MSE 里要特别处理 `(N,1)` 与 `(N,)`？**
A：numpy 会把它们广播成 `(N,N)` 的笛卡尔组合，损失和梯度都会错但不报错。
`BCEWithLogitsLoss` 与 `MSELoss` 内部都显式把标签 reshape 为 `(N,1)` 规避该陷阱
（DonkeyCar 严格评测曾因此一度学不动，见 `docs/实验报告.md` 问题记录）。

---

## 8. 输出产物索引

| 目录 | 内容 |
|---|---|
| `outputs/exp1/` | 扩展① 计算图（表达式 / MLP） |
| `outputs/exp2/` | 扩展② 梯度检验报告 |
| `outputs/exp3/` | 扩展③ 4 张分析图 + `分析结论.md` |
| `outputs/exp4/` | 扩展④ 5 张对比图 + `预处理演示结论.md` |
| `outputs/exp5/` | 扩展⑤ 6 张图 + `优化功能演示结论.md` + `model_demo.npz` |
| `outputs/linear_regression/` `logistic_regression/` `iris/` | 经典任务结果图 |
| `outputs/mnist/` | 自研 CNN 曲线、预测示例、`mnist_result.json` |
| `outputs/pytorch_benchmark/` | PyTorch 曲线、结果 json、`对比结果.md` |
| `outputs/donkeycar/` | 演示图 + **严格评测**：`测试报告.md`、开环误差分布、鲁棒性、多赛道闭环、推理延迟、结果 json |
| `outputs/donkeycar_vit/` | ViT：`测试报告.md`、模型对比、鲁棒性对比、注意力图、闭环、训练曲线、结果 json |
| `outputs/donkeycar_resnet/` | ResNet：`测试报告.md`、三方对比、鲁棒性对比、闭环、训练曲线、结果 json |
| `outputs/tuning/` | 调参：`调参报告.md`、增强/优化器/控制后处理三张图、结果 json |
| `outputs/web/` | Web 看板：训练好的 npz、`训练摘要.json`（指标 + 参数量 + FLOPs） |
| `data/mnist/` | MNIST 原始数据缓存（首次运行自动生成） |

---

## 9. 文档索引

| 文档 | 内容 |
|---|---|
| `docs/API契约.md` | 全部模块的接口签名与输出约定（开发基准） |
| **MF-SDD-01** | [`docs/需求分析与可行性分析.md`](docs/需求分析与可行性分析.md) | **《软件需求分析报告》**（余航）：F1–F29 功能需求、非功能需求、四维可行性、风险对策 |
| **MF-SDD-02** | [`docs/系统概要设计报告.md`](docs/系统概要设计报告.md) | **《系统概要设计报告》**（周康文）：DG1–DG7 设计目标、分层架构、模块与依赖矩阵、接口约定、数据设计与防泄漏、部署设计、8 项设计决策 |
| **MF-SDD-03** | [`docs/详细设计.md`](docs/详细设计.md) | **《系统详细设计报告》**（王加轩）：总体架构、核心数据结构、im2col/反向传播/交叉熵/Adam 等算法推导、扩展项设计、测试结果 |
| **MF-PM-01** | [`docs/审核分工.md`](docs/审核分工.md) | **《项目分工与审核验收清单》**（张奕驰）：正式六人分工表、审核任务卡、交叉复核、基线数据、签字表 |
| **MF-PM-02** | [`docs/系统开发计划.md`](docs/系统开发计划.md) | **《系统开发计划》**（张奕驰）：目标与非目标、WBS 33 项任务、五阶段里程碑、甘特、协作模式、质量保证、8 项风险、验收标准 |
| **MF-PM-03** | [`docs/系统过程记录.md`](docs/系统过程记录.md) | **《系统过程记录》**（张奕驰）：需求追溯与变更记录、五阶段开发日志、12 条问题缺陷记录、版本基线、评审记录、工时统计 |
| **MF-ST-01** | [`docs/自动驾驶系统测试报告.md`](docs/自动驾驶系统测试报告.md) | **《自动驾驶系统测试报告》**（蔡煦嘉）：测试协议、11 类用例与结果、物理可行性计算、缺陷汇总、三方指标表、遗留风险 |
| **MF-EX-01** | [`docs/实验报告.md`](docs/实验报告.md) | 《实验报告》（余航）：五项扩展与应用结果汇总，内嵌全部图表 |
| **MF-API-01** | [`docs/API契约.md`](docs/API契约.md) | 《框架 API 契约》：18 节模块接口规范 |
| **MF-GD-01** | [`docs/阅读指南.md`](docs/阅读指南.md) | 《代码阅读指南》总纲 + `docs/guide/` 40 份单文件指南 |
| `docs/阅读指南.md` | **代码阅读总纲**：4 条阅读路线、模块依赖图、34 份单文件指南索引、调试技巧 |
| `docs/guide/` | 34 份单文件指南：定位/结构速览/逐段讲解/调用关系/易错点/自检问题 |
| — | [`docs/开发历程.md`](docs/开发历程.md) | **3 个月开发历程**：总览、月度分布、10 个里程碑、50 条提交记录与文件明细 |
| `docs/审核分工.md` | 六人审核范围、每人任务卡、交叉复核、问题单规范、基线数据与签字表 |
| `proposal.md` | 项目立项书（背景、目标、技术路线、进度、风险） |
