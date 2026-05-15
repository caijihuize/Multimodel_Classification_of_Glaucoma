# 多模态青光眼分级（眼底图 + OCT）

基于 **2D 眼底彩色图像** 与 **3D OCT 体数据**（由多张灰度切片组成）的双分支网络，对青光眼进行 **三分类**：非青光眼（`non`）、早期（`early`）、中晚期（`mid_advanced`）。核心实现见 `function_define.py`，数据下载、训练与测试分别放在 Jupyter Notebook 中。

## 项目结构

| 文件 | 说明 |
|------|------|
| `function_define.py` | 数据集类 `GlaucomaMultimodalDataset` / `GlaucomaTestDataset`，模型 `MultimodalNet`，混淆矩阵与 Cohen's Kappa 等指标 |
| `step1_downloads.ipynb` | 从百度飞桨 CDN 下载分卷数据集、合并并解压 |
| `step2_training.ipynb` | 读取训练集与标签、划分验证集、训练并保存权重与训练日志 |
| `step3_testing.ipynb` | 加载权重，对测试集推理并导出赛题格式 CSV |
| `visualize_training.py` | 读取 `shared-nvme/training_history.json` 绘制损失、准确率、Kappa、混淆矩阵等图 |

## 模型说明（`MultimodalNet`）

- **2D 分支**：`torchvision.models.resnet18`（`pretrained=False`），将最后一层全连接改为输出 **128 维** 特征。
- **3D 分支**：`Conv3d` + `ReLU` + `AdaptiveAvgPool3d((8,4,4))` + 全连接至 **128 维**。
- **融合**：将两路 128 维向量 **拼接** 为 256 维，经 `Linear(256, 3)` 输出 logits（三分类）。

数据管线中，OCT 在原始 256 张切片上按索引 **均匀采样** `num_slices` 张（默认实现里由构造参数 `num_slices` 控制，训练 Notebook 中示例为 64）。

## 环境依赖

建议使用 **Python 3.10+**，并安装 **PyTorch** 与 **torchvision**（需与本地 CUDA 版本匹配，以 [PyTorch 官网](https://pytorch.org/get-started/locally/) 为准）。

其余常用依赖示例：

```bash
pip install numpy pandas pillow openpyxl scikit-learn matplotlib seaborn requests tqdm
```

Notebook 内对 GPU 的检查与说明针对 CUDA 环境；无 GPU 时可将设备设为 CPU，但大图训练会非常慢。

## 数据准备

1. 运行 **`step1_downloads.ipynb`**：下载 `task1_gamma_grading.tar.gz.00` / `.01` 并合并为 `task1_gamma_grading.tar.gz`，解压到 `shared-nvme/extract_to/`（若 Notebook 在解压后删除压缩包，请保留解压结果目录）。
2. 解压后的目录布局（与 Notebook 中路径一致）应包含：
   - **训练**：`<项目根>/shared-nvme/extract_to/Glaucoma_grading/training/multi-modality_images/`
   - **训练标签**：`.../training/glaucoma_grading_training_GT.xlsx`（含 `data` 与 `non` / `early` / `mid_advanced` 三列 one-hot，代码中取 argmax 作为类别索引）
   - **测试**：`.../testing/multi-modality_images/`
3. 单个训练样本目录约定（与 `function_define.py` 一致）：
   - 眼底图：`{data_dir}/{id}/{id}.jpg`
   - OCT 切片：`{data_dir}/{id}/{id}/{i}_image.jpg`，其中 `i` 为 `0`～`255` 的切片索引。

## 使用流程

### 1. 训练（`step2_training.ipynb`）

- 配置 `DATA_DIR`、`LABEL_PATH` 以及 `IMG_SIZE`、`SLICE_SIZE`、`NUM_SLICES`、`BATCH_SIZE`、`EPOCHS`、`LEARNING_RATE` 等。
- 默认将带标签的 100 例按 **8:2** 随机划分训练 / 验证（`random_split`，种子 42）。
- 训练结束后会写入（均在 `shared-nvme/` 下，相对项目根目录）：
  - `multimodal_glaucoma_model.pth`：模型 `state_dict`
  - `training_history.json` / `training_history.csv`：每轮指标
  - `training_config.json`：超参与样本数等
  - `confusion_matrix.csv`：最后一轮验证集混淆矩阵（若已计算）

### 2. 测试集推理（`step3_testing.ipynb`）

- 设置 `TEST_DATA_DIR`、`MODEL_PATH`，以及 **`IMG_SIZE` / `SLICE_SIZE` / `NUM_SLICES` 必须与训练保存权重时一致**，否则张量形状与特征分布不匹配，推理无效。
- 输出：`shared-nvme/Classification_Results.csv`，列为 `data, non, early, mid_advanced`（互斥 one-hot，预测类对应列为 1）。

> **注意**：仓库中训练 Notebook 当前示例为 `IMG_SIZE = (299, 200)`、`SLICE_SIZE = (128, 248)`、`NUM_SLICES = 64`；测试 Notebook 里若曾改为其他分辨率，加载同一 `.pth` 前应改回与训练完全一致。

### 3. 训练曲线可视化（可选）

在项目根目录执行（需已存在 `shared-nvme/training_history.json`）：

```bash
python visualize_training.py
```

图表默认输出到 `shared-nvme/figures/`。脚本中默认中文字体包含 `SimHei` 等，Linux 环境若缺字体可改为本机已安装字体或注释中文标题。

## 标签与类别映射

| 标签索引 | 含义 | CSV 列 |
|----------|------|--------|
| 0 | 非青光眼 | `non=1` |
| 1 | 早期青光眼 | `early=1` |
| 2 | 中或晚期青光眼 | `mid_advanced=1` |

## 评价指标（`function_define.py`）

- **准确率**：由混淆矩阵对角线之和除以总样本数。
- **Cohen's Kappa**：由混淆矩阵计算，用于衡量与随机一致相比的分类一致性；另有 `score = kappa * 10` 供赛题或报表使用。

## 常见问题

- **显存不足**：在 Notebook 中减小 `IMG_SIZE`、`SLICE_SIZE` 或 `NUM_SLICES`，并保持训练与测试一致；`BATCH_SIZE` 已常为 1。
- **`resnet18(pretrained=False)` 警告**：来自 torchvision 版本 API 变更，不影响当前逻辑；新版本可改为 `weights=None`。
- **Windows 上 DataLoader**：Notebook 中 `num_workers=0` 已避免多进程加载大图时的常见问题。

## 许可证与数据

数据集来源与使用范围请遵循 **百度飞桨 / 赛题方** 的原始协议；本仓库代码仅供学习与研究参考。
