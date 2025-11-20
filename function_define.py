import os
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset

import torch.nn as nn
import torchvision.models as models

from sklearn.metrics import confusion_matrix



class GlaucomaMultimodalDataset(Dataset):
    """
    青光眼多模态数据集类
    
    加载每个样本的：
    1. 2D 彩色眼底图像 (fundus image)
    2. 256 张 OCT 灰度切片 (OCT volume slices)
    3. 分类标签 (non, early, mid_advanced)
    """
    
    def __init__(self, data_dir, label_path, img_size=(2992, 2000), slice_size=(512, 992), num_slices=128):
        """
        初始化数据集
        
        Args:
            data_dir: 数据目录路径
            label_path: 标签 Excel 文件路径
            img_size: 眼底图像尺寸 (height, width)
            slice_size: OCT 切片尺寸 (height, width)
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.slice_size = slice_size
        self.num_slices = num_slices
        

        # 读取标签文件
        self.annotations = pd.read_excel(label_path, dtype={'data': str})
        # 将多列标签转换为单列标签索引 (0: non, 1: early, 2: mid_advanced)
        self.annotations['label'] = self.annotations[['non', 'early', 'mid_advanced']].values.argmax(axis=1)

    def __len__(self):
        """返回数据集大小"""
        return len(self.annotations)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            main_tensor: 眼底图像张量 [3, H, W]
            volume_tensor: OCT 体积张量 [num_slices, 1, H, W]
            label: 标签 (0: non, 1: early, 2: mid_advanced)
        """
        # 获取图像 ID，补零到 4 位
        img_id = str(self.annotations.iloc[idx]['data']).zfill(4)

        # === 1. 加载 2D 彩色眼底图 ===
        main_img_path = os.path.join(self.data_dir, img_id, f"{img_id}.jpg")
        if not os.path.exists(main_img_path):
            raise FileNotFoundError(f"Main image not found: {main_img_path}")

        main_img = Image.open(main_img_path).convert("RGB")
        main_img = main_img.resize(self.img_size, Image.Resampling.LANCZOS)  # 使用高质量重采样
        main_array = np.array(main_img).astype(np.float32) / 255.0  # 归一化到 [0, 1]
        main_tensor = torch.from_numpy(main_array).permute(2, 0, 1)  # [H, W, 3] -> [3, H, W]

        # === 2. 加载 256 张 OCT 灰度切片 ===
        slices_arrays = []
        # 均匀采样：从256张中选取num_slices张
        slice_indices = np.linspace(0, 255, self.num_slices, dtype=int)

        for i in slice_indices:
            slice_path = os.path.join(self.data_dir, img_id, img_id, f"{i}_image.jpg")
            if not os.path.exists(slice_path):
                raise FileNotFoundError(f"Slice {i} not found: {slice_path}")

            slice_img = Image.open(slice_path).convert("L")  # 转换为灰度图
            slice_img = slice_img.resize(self.slice_size, Image.Resampling.LANCZOS)  # 使用高质量重采样
            arr = np.array(slice_img).astype(np.float32) / 255.0  # 归一化到 [0, 1]
            slices_arrays.append(arr[None, :, :])  # [H, W] -> [1, H, W]

        # 堆叠切片: [num_slices, 1, H, W]
        volume_array = np.stack(slices_arrays, axis=0)
        volume_tensor = torch.from_numpy(volume_array)

        # === 3. 获取标签 ===
        label = int(self.annotations.iloc[idx]['label'])

        return main_tensor, volume_tensor, label

class GlaucomaTestDataset(Dataset):
    """
    青光眼多模态测试数据集类（无标签）
    
    加载每个样本的：
    1. 2D 彩色眼底图像 (fundus image)
    2. 256 张 OCT 灰度切片 (OCT volume slices)
    """
    
    def __init__(self, data_dir, sample_ids, img_size=(2992, 2000), slice_size=(512, 992), num_slices=128):
        """
        初始化测试数据集
        
        Args:
            data_dir: 数据目录路径
            sample_ids: 样本ID列表，例如 ['0101', '0102', ..., '0200']
            img_size: 眼底图像尺寸 (height, width)
            slice_size: OCT 切片尺寸 (height, width)
            num_slices: OCT 切片数量
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.slice_size = slice_size
        self.num_slices = num_slices
        self.sample_ids = [str(sid).zfill(4) for sid in sample_ids]  # 确保ID是4位数字

    def __len__(self):
        """返回数据集大小"""
        return len(self.sample_ids)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        获取单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            main_tensor: 眼底图像张量 [3, H, W]
            volume_tensor: OCT 体积张量 [num_slices, 1, H, W]
            img_id: 图像ID（字符串）
        """
        # 获取图像 ID
        img_id = self.sample_ids[idx]

        # === 1. 加载 2D 彩色眼底图 ===
        main_img_path = os.path.join(self.data_dir, img_id, f"{img_id}.jpg")
        if not os.path.exists(main_img_path):
            raise FileNotFoundError(f"Main image not found: {main_img_path}")

        main_img = Image.open(main_img_path).convert("RGB")
        main_img = main_img.resize(self.img_size, Image.Resampling.LANCZOS)
        main_array = np.array(main_img).astype(np.float32) / 255.0
        main_tensor = torch.from_numpy(main_array).permute(2, 0, 1)  # [H, W, 3] -> [3, H, W]

        # === 2. 加载 OCT 灰度切片 ===
        slices_arrays = []
        slice_indices = np.linspace(0, 255, self.num_slices, dtype=int)

        for i in slice_indices:
            slice_path = os.path.join(self.data_dir, img_id, img_id, f"{i}_image.jpg")
            if not os.path.exists(slice_path):
                raise FileNotFoundError(f"Slice {i} not found: {slice_path}")

            slice_img = Image.open(slice_path).convert("L")
            slice_img = slice_img.resize(self.slice_size, Image.Resampling.LANCZOS)
            arr = np.array(slice_img).astype(np.float32) / 255.0
            slices_arrays.append(arr[None, :, :])  # [H, W] -> [1, H, W]

        # 堆叠所有切片: [num_slices, 1, H, W]
        volume_array = np.stack(slices_arrays, axis=0)
        volume_tensor = torch.from_numpy(volume_array)

        return main_tensor, volume_tensor, img_id

class MultimodalNet(nn.Module):
    """
    多模态融合网络
    
    架构：
    - 2D 分支：使用 ResNet18 提取眼底图像特征
    - 3D 分支：使用 3D CNN 提取 OCT 体积特征
    - 融合层：将两个分支的特征拼接后进行分类
    """
    
    def __init__(self):
        super().__init__()
        # 2D 分支：ResNet18 用于眼底图像特征提取
        # 输出特征维度：128
        resnet18 = models.resnet18(pretrained=False)
        # 修改最后一层，输出128维特征
        resnet18.fc = nn.Linear(resnet18.fc.in_features, 128)
        self.branch_2d = resnet18
        
        # 3D 分支：3D CNN 用于 OCT 体积特征提取
        # 输入: [B, 1, num_slices, H, W]
        # 输出: [B, 128]
        self.branch_3d = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),  # 3D 卷积
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((8, 4, 4)),  # 自适应池化到固定尺寸
            nn.Flatten(),  # 展平
            nn.Linear(16 * 8 * 4 * 4, 128)  # 全连接层
        )
        
        # 分类器：融合两个分支的特征 (128 + 128 = 256)
        # 输出 3 个类别：non, early, mid_advanced
        self.classifier = nn.Linear(256, 3)

    def forward(self, x2d: torch.Tensor, x3d: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x2d: 2D 眼底图像 [B, 3, H, W]
            x3d: 3D OCT 体积 [B, num_slices, 1, H, W]
        
        Returns:
            logits: 分类 logits [B, 3]
        """
        # 转换 3D 体积的维度: [B, num_slices, 1, H, W] -> [B, 1, num_slices, H, W]
        x3d = x3d.permute(0, 2, 1, 3, 4)  # [B, C=1, D=256, H, W]
        
        # 提取特征
        feat2d = self.branch_2d(x2d)      # [B, 128]
        feat3d = self.branch_3d(x3d)      # [B, 128]
        
        # 特征融合
        fused = torch.cat([feat2d, feat3d], dim=1)  # [B, 256]
        
        # 分类
        return self.classifier(fused)     # [B, 3]

def calculate_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> np.ndarray:
    """
    计算混淆矩阵
    
    Args:
        y_true: 真实标签 [N]
        y_pred: 预测标签 [N]
        num_classes: 类别数量（默认3：non, early, mid_advanced）
    
    Returns:
        confusion_matrix: 混淆矩阵 [num_classes, num_classes]
    """
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

def calculate_cohens_kappa(confusion_matrix: np.ndarray) -> float:
    """
    计算 Cohen's kappa 系数
    
    公式：κ = (p0 - pe) / (1 - pe)
    其中：
    - p0 = 混淆矩阵对角线元素之和 / 整个矩阵元素之和 (即准确率 Acc)
    - pe = ∑_i (第i行元素之和 * 第i列元素之和) / (矩阵所有元素之和)^2
    
    Args:
        confusion_matrix: 混淆矩阵 [num_classes, num_classes]
    
    Returns:
        kappa: Cohen's kappa 系数 (范围: -1 到 1)
    """
    # 计算 p0 (观察一致性，即准确率)
    total_samples = np.sum(confusion_matrix)
    if total_samples == 0:
        return 0.0
    
    diagonal_sum = np.trace(confusion_matrix)  # 对角线元素之和
    p0 = diagonal_sum / total_samples  # 准确率
    
    # 计算 pe (期望一致性)
    row_sums = np.sum(confusion_matrix, axis=1)  # 每行之和 [num_classes]
    col_sums = np.sum(confusion_matrix, axis=0)  # 每列之和 [num_classes]
    
    pe = np.sum(row_sums * col_sums) / (total_samples ** 2)
    
    # 计算 kappa
    if pe == 1.0:
        # 如果期望一致性为1，说明所有预测都是随机的，kappa应该为0
        return 0.0
    
    kappa = (p0 - pe) / (1 - pe)
    return kappa


def calculate_metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> dict:
    """
    从预测结果计算所有评价指标
    
    Args:
        y_true: 真实标签 [N]
        y_pred: 预测标签 [N]
        num_classes: 类别数量
    
    Returns:
        metrics: 包含准确率、混淆矩阵、kappa系数的字典
    """
    # 计算混淆矩阵
    cm = calculate_confusion_matrix(y_true, y_pred, num_classes)
    
    # 计算准确率
    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0.0
    
    # 计算 Cohen's kappa
    kappa = calculate_cohens_kappa(cm)
    
    # 计算最终得分
    score = kappa * 10
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'kappa': kappa,
        'score': score
    }