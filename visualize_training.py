"""
训练过程可视化脚本
用于读取训练历史数据并生成可视化图表，便于论文使用
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
rcParams['figure.figsize'] = 10, 6

def load_training_history(data_dir="shared-nvme"):
    """
    加载训练历史数据
    
    Args:
        data_dir: 数据目录路径
    
    Returns:
        train_history: 训练历史字典
        config_info: 训练配置信息
    """
    # 加载训练历史
    history_path = os.path.join(data_dir, "training_history.json")
    if not os.path.exists(history_path):
        raise FileNotFoundError(f"训练历史文件不存在: {history_path}")
    
    with open(history_path, 'r', encoding='utf-8') as f:
        train_history = json.load(f)
    
    # 加载训练配置
    config_path = os.path.join(data_dir, "training_config.json")
    config_info = None
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config_info = json.load(f)
    
    return train_history, config_info

def plot_training_curves(train_history, save_dir="shared-nvme/figures"):
    """
    绘制训练曲线（包含训练集和验证集）
    
    Args:
        train_history: 训练历史字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    epochs = train_history['epoch']
    train_losses = train_history['train_loss']
    train_accuracies = train_history['train_accuracy']
    val_losses = train_history['val_loss']
    val_accuracies = train_history['val_accuracy']
    
    # 1. 损失曲线（训练集和验证集对比）
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', linewidth=2, marker='o', markersize=4, label='Training Loss')
    plt.plot(epochs, val_losses, 'r--', linewidth=2, marker='s', markersize=4, label='Validation Loss')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Loss', fontsize=12, fontweight='bold')
    plt.title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_path = os.path.join(save_dir, 'training_loss.png')
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    print(f"✅ 损失曲线已保存: {loss_path}")
    plt.close()
    
    # 2. 准确率曲线（训练集和验证集对比）
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracies, 'g-', linewidth=2, marker='o', markersize=4, label='Training Accuracy')
    plt.plot(epochs, val_accuracies, 'orange', linestyle='--', linewidth=2, marker='s', markersize=4, label='Validation Accuracy')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Training and Validation Accuracy Curves', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    acc_path = os.path.join(save_dir, 'training_accuracy.png')
    plt.savefig(acc_path, dpi=300, bbox_inches='tight')
    print(f"✅ 准确率曲线已保存: {acc_path}")
    plt.close()
    
    # 3. 损失和准确率在同一图中（双Y轴）
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    
    line1 = ax1.plot(epochs, train_losses, 'b-', linewidth=2, marker='o', markersize=4, label='Train Loss')
    line3 = ax1.plot(epochs, val_losses, 'r--', linewidth=2, marker='s', markersize=4, label='Val Loss')
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    
    line2 = ax2.plot(epochs, train_accuracies, 'g-', linewidth=2, marker='^', markersize=4, label='Train Acc')
    line4 = ax2.plot(epochs, val_accuracies, 'orange', linestyle='--', linewidth=2, marker='v', markersize=4, label='Val Acc')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    
    # 合并图例
    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', fontsize=10)
    
    plt.title('Training and Validation Loss and Accuracy', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    combined_path = os.path.join(save_dir, 'training_loss_accuracy.png')
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    print(f"✅ 损失和准确率曲线已保存: {combined_path}")
    plt.close()

def plot_kappa_curve(train_history, save_dir="shared-nvme/figures"):
    """
    绘制Kappa系数曲线（包含训练集和验证集）
    
    Args:
        train_history: 训练历史字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 过滤掉None值
    train_kappa_epochs = [e for e, k in zip(train_history['epoch'], train_history['train_kappa']) if k is not None]
    train_kappa_values = [k for k in train_history['train_kappa'] if k is not None]
    val_kappa_epochs = [e for e, k in zip(train_history['epoch'], train_history['val_kappa']) if k is not None]
    val_kappa_values = [k for k in train_history['val_kappa'] if k is not None]
    
    if not train_kappa_values and not val_kappa_values:
        print("⚠️ 没有Kappa数据可绘制")
        return
    
    plt.figure(figsize=(10, 6))
    if train_kappa_values:
        plt.plot(train_kappa_epochs, train_kappa_values, 'r-', linewidth=2, marker='^', markersize=6, label='Train Kappa')
    if val_kappa_values:
        plt.plot(val_kappa_epochs, val_kappa_values, 'purple', linestyle='--', linewidth=2, marker='s', markersize=6, label='Val Kappa')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Kappa Coefficient', fontsize=12, fontweight='bold')
    plt.title('Training and Validation Cohen\'s Kappa Coefficient', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    kappa_path = os.path.join(save_dir, 'training_kappa.png')
    plt.savefig(kappa_path, dpi=300, bbox_inches='tight')
    print(f"✅ Kappa系数曲线已保存: {kappa_path}")
    plt.close()

def plot_confusion_matrix(train_history, save_dir="shared-nvme/figures"):
    """
    绘制混淆矩阵（验证集）
    
    Args:
        train_history: 训练历史字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if train_history['confusion_matrix'] is None:
        print("⚠️ 没有混淆矩阵数据可绘制")
        return
    
    cm = np.array(train_history['confusion_matrix'])
    class_names = ['Non-glaucoma', 'Early glaucoma', 'Mid-Advanced glaucoma']
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, 
                yticklabels=class_names, cbar_kws={'label': 'Count'}, 
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix (Validation Set)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"✅ 混淆矩阵已保存: {cm_path}")
    plt.close()
    
    # 打印混淆矩阵数值
    print("\n混淆矩阵 (验证集):")
    print(f"{'':15s} {'Non':>10s} {'Early':>10s} {'Mid-Adv':>10s}")
    for i, name in enumerate(class_names):
        print(f"{name:15s} {cm[i,0]:10d} {cm[i,1]:10d} {cm[i,2]:10d}")

def plot_all_metrics(train_history, save_dir="shared-nvme/figures"):
    """
    绘制所有指标的综合图（包含训练集和验证集）
    
    Args:
        train_history: 训练历史字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    epochs = train_history['epoch']
    train_losses = train_history['train_loss']
    train_accuracies = train_history['train_accuracy']
    val_losses = train_history['val_loss']
    val_accuracies = train_history['val_accuracy']
    
    # 过滤Kappa数据
    train_kappa_epochs = [e for e, k in zip(epochs, train_history['train_kappa']) if k is not None]
    train_kappa_values = [k for k in train_history['train_kappa'] if k is not None]
    val_kappa_epochs = [e for e, k in zip(epochs, train_history['val_kappa']) if k is not None]
    val_kappa_values = [k for k in train_history['val_kappa'] if k is not None]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 损失曲线（训练集和验证集）
    axes[0, 0].plot(epochs, train_losses, 'b-', linewidth=2, marker='o', markersize=3, label='Train')
    axes[0, 0].plot(epochs, val_losses, 'r--', linewidth=2, marker='s', markersize=3, label='Val')
    axes[0, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Loss Curves', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=10)
    
    # 2. 准确率曲线（训练集和验证集）
    axes[0, 1].plot(epochs, train_accuracies, 'g-', linewidth=2, marker='o', markersize=3, label='Train')
    axes[0, 1].plot(epochs, val_accuracies, 'orange', linestyle='--', linewidth=2, marker='s', markersize=3, label='Val')
    axes[0, 1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Accuracy Curves', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=10)
    
    # 3. Kappa曲线（训练集和验证集）
    if train_kappa_values or val_kappa_values:
        if train_kappa_values:
            axes[1, 0].plot(train_kappa_epochs, train_kappa_values, 'r-', linewidth=2, marker='^', markersize=4, label='Train')
        if val_kappa_values:
            axes[1, 0].plot(val_kappa_epochs, val_kappa_values, 'purple', linestyle='--', linewidth=2, marker='s', markersize=4, label='Val')
        axes[1, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Kappa Coefficient', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Cohen\'s Kappa', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend(fontsize=10)
    
    # 4. 混淆矩阵
    if train_history['confusion_matrix'] is not None:
        cm = np.array(train_history['confusion_matrix'])
        class_names = ['Non', 'Early', 'Mid-Adv']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names,
                   ax=axes[1, 1], cbar_kws={'label': 'Count'})
        axes[1, 1].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        axes[1, 1].set_ylabel('True', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Confusion Matrix (Val)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    all_metrics_path = os.path.join(save_dir, 'all_metrics.png')
    plt.savefig(all_metrics_path, dpi=300, bbox_inches='tight')
    print(f"✅ 综合指标图已保存: {all_metrics_path}")
    plt.close()

def print_training_summary(train_history, config_info=None):
    """
    打印训练结果摘要（包含训练集和验证集）
    
    Args:
        train_history: 训练历史字典
        config_info: 训练配置信息
    """
    print("\n" + "=" * 60)
    print("训练结果摘要")
    print("=" * 60)
    
    if config_info:
        print(f"训练配置:")
        print(f"  - Epochs: {config_info.get('epochs', 'N/A')}")
        print(f"  - Batch Size: {config_info.get('batch_size', 'N/A')}")
        print(f"  - Learning Rate: {config_info.get('learning_rate', 'N/A')}")
        print(f"  - Train Samples: {config_info.get('train_samples', 'N/A')}")
        print(f"  - Val Samples: {config_info.get('val_samples', 'N/A')}")
        print(f"  - Total Samples: {config_info.get('total_samples', 'N/A')}")
        print(f"  - Model Parameters: {config_info.get('model_params', 'N/A'):,}")
        print()
    
    print(f"训练结果:")
    print(f"  - 总训练轮数: {len(train_history['epoch'])}")
    
    print(f"\n训练集:")
    print(f"  - 最终损失: {train_history['train_loss'][-1]:.4f}")
    print(f"  - 最终准确率: {train_history['train_accuracy'][-1]:.4f}")
    train_kappa_values = [k for k in train_history['train_kappa'] if k is not None]
    if train_kappa_values:
        print(f"  - 最终Kappa: {train_kappa_values[-1]:.4f}")
        train_score_values = [s for s in train_history['train_score'] if s is not None]
        if train_score_values:
            print(f"  - 最终Score: {train_score_values[-1]:.4f}")
    
    print(f"\n验证集:")
    print(f"  - 最终损失: {train_history['val_loss'][-1]:.4f}")
    print(f"  - 最终准确率: {train_history['val_accuracy'][-1]:.4f}")
    val_kappa_values = [k for k in train_history['val_kappa'] if k is not None]
    if val_kappa_values:
        print(f"  - 最终Kappa: {val_kappa_values[-1]:.4f}")
        val_score_values = [s for s in train_history['val_score'] if s is not None]
        if val_score_values:
            print(f"  - 最终Score: {val_score_values[-1]:.4f}")
    
    print("=" * 60)

def main():
    """主函数"""
    print("=" * 60)
    print("训练过程可视化")
    print("=" * 60)
    
    # 数据目录
    data_dir = "shared-nvme"
    save_dir = os.path.join(data_dir, "figures")
    
    # 加载数据
    print("\n正在加载训练历史数据...")
    try:
        train_history, config_info = load_training_history(data_dir)
        print("数据加载成功")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # 生成所有可视化图表
    print("\n正在生成可视化图表...")
    plot_training_curves(train_history, save_dir)
    plot_kappa_curve(train_history, save_dir)
    plot_confusion_matrix(train_history, save_dir)
    plot_all_metrics(train_history, save_dir)
    
    # 打印摘要
    print_training_summary(train_history, config_info)
    
    print(f"\n📊 所有可视化图表已保存到: {save_dir}")

if __name__ == "__main__":
    main()