"""
ResNet-UMAP 分类任务示例

这个示例展示了如何：
1. 在CIFAR-10风格的数据集上训练ResNet-UMAP分类器
2. 同时进行降维和分类
3. 可视化训练过程
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt


def generate_cifar_like_data(
    n_samples: int = 5000,
    image_size: Tuple[int, int] = (32, 32),
    n_classes: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    生成类似CIFAR的合成数据
    
    参数:
        n_samples: 样本数
        image_size: 图像尺寸
        n_classes: 类别数
    
    返回:
        (images, labels)
    """
    np.random.seed(42)
    torch.manual_seed(42)
    
    n_channels = 3
    images = torch.zeros(n_samples, n_channels, image_size[0], image_size[1])
    labels = torch.randint(0, n_classes, (n_samples,))
    
    class_colors = [
        (0.8, 0.2, 0.2),
        (0.2, 0.8, 0.2),
        (0.2, 0.2, 0.8),
        (0.8, 0.8, 0.2),
        (0.8, 0.2, 0.8),
        (0.2, 0.8, 0.8),
        (0.5, 0.5, 0.5),
        (0.9, 0.5, 0.2),
        (0.5, 0.2, 0.9),
        (0.2, 0.9, 0.5),
    ]
    
    for idx in range(n_samples):
        cls = labels[idx].item()
        color = class_colors[cls % len(class_colors)]
        
        for c in range(n_channels):
            base = color[c] + np.random.randn(image_size[0], image_size[1]) * 0.1
            images[idx, c] = torch.from_numpy(np.clip(base, 0, 1))
        
        pattern_size = 8
        start_h = np.random.randint(0, image_size[0] - pattern_size)
        start_w = np.random.randint(0, image_size[1] - pattern_size)
        
        pattern = torch.randn(pattern_size, pattern_size) * 0.2 + 0.5
        for c in range(n_channels):
            images[idx, c, start_h:start_h+pattern_size, start_w:start_w+pattern_size] += pattern
            images[idx, c] = torch.clamp(images[idx, c], 0, 1)
    
    return images, labels


def plot_training_history(history: Dict[str, List[float]], save_path: str = None):
    """
    绘制训练历史
    
    参数:
        history: 训练历史字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    if history['train_loss']:
        ax1.plot(history['train_loss'], label='Train Loss', color='blue')
    if history['val_loss'] and any(not np.isinf(x) for x in history['val_loss']):
        val_loss_clean = [x if not np.isinf(x) else None for x in history['val_loss']]
        ax1.plot(val_loss_clean, label='Val Loss', color='orange')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    if history['train_acc'] and any(x > 0 for x in history['train_acc']):
        ax2.plot(history['train_acc'], label='Train Acc', color='blue')
    if history['val_acc'] and any(x > 0 for x in history['val_acc']):
        ax2.plot(history['val_acc'], label='Val Acc', color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    if history['train_class_loss']:
        ax3.plot(history['train_class_loss'], label='Classification Loss', color='green')
    if history['train_umap_loss']:
        ax3.plot(history['train_umap_loss'], label='UMAP Loss', color='red')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.set_title('Loss Components (Train)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    if history['learning_rate']:
        ax4.plot(history['learning_rate'], color='purple')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Learning Rate')
    ax4.set_title('Learning Rate Schedule')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史图已保存到: {save_path}")
    
    plt.show()


def demo_classification():
    """
    分类任务示例
    """
    print("=" * 70)
    print("ResNet-UMAP 分类任务示例")
    print("=" * 70)
    
    print("\n--- 步骤1: 准备数据 ---")
    
    n_samples = 5000
    image_size = (32, 32)
    n_classes = 10
    
    print(f"生成 {n_samples} 张 {image_size} 的合成图像...")
    images, labels = generate_cifar_like_data(
        n_samples=n_samples,
        image_size=image_size,
        n_classes=n_classes
    )
    
    print(f"数据形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
    print(f"类别分布: {np.bincount(labels.numpy())}")
    
    dataset = TensorDataset(images, labels)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)
    test_size = n_samples - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    batch_size = 64
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"\n数据集划分:")
    print(f"  训练集: {train_size} 样本")
    print(f"  验证集: {val_size} 样本")
    print(f"  测试集: {test_size} 样本")
    
    print("\n--- 步骤2: 比较不同模型 ---")
    
    print("\n" + "-" * 70)
    print("模型1: 纯ResNet分类器（无UMAP）")
    print("-" * 70)
    
    from resnet_umap import ResNetUMAPClassifier, ResNetUMAPConfig, TrainingConfig, train_resnet_umap
    
    config_no_umap = ResNetUMAPConfig(
        resnet_version='resnet18',
        pretrained=False,
        n_components=64,
        umap_loss_weight=0.0,
        dropout_rate=0.2,
    )
    
    model_no_umap = ResNetUMAPClassifier(
        n_classes=n_classes,
        config=config_no_umap
    )
    
    train_config_no_umap = TrainingConfig(
        epochs=10,
        batch_size=batch_size,
        learning_rate=1e-3,
        use_umap_loss=False,
        early_stopping_patience=5,
        eval_interval=1,
        save_dir='./classification_demo_checkpoints',
        experiment_name='no_umap',
    )
    
    print("\n训练纯ResNet分类器...")
    history_no_umap = train_resnet_umap(
        model=model_no_umap,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config_no_umap,
    )
    
    print("\n" + "-" * 70)
    print("模型2: ResNet-UMAP分类器（带UMAP损失）")
    print("-" * 70)
    
    config_with_umap = ResNetUMAPConfig(
        resnet_version='resnet18',
        pretrained=False,
        n_components=64,
        umap_loss_weight=0.1,
        dropout_rate=0.2,
    )
    
    model_with_umap = ResNetUMAPClassifier(
        n_classes=n_classes,
        config=config_with_umap
    )
    
    train_config_with_umap = TrainingConfig(
        epochs=10,
        batch_size=batch_size,
        learning_rate=1e-3,
        use_umap_loss=True,
        umap_loss_weight=0.1,
        early_stopping_patience=5,
        eval_interval=1,
        save_dir='./classification_demo_checkpoints',
        experiment_name='with_umap',
    )
    
    print("\n训练ResNet-UMAP分类器...")
    history_with_umap = train_resnet_umap(
        model=model_with_umap,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config_with_umap,
    )
    
    print("\n--- 步骤3: 模型评估 ---")
    
    from resnet_umap import evaluate_model
    
    print("\n" + "-" * 70)
    print("评估纯ResNet分类器")
    print("-" * 70)
    
    results_no_umap = evaluate_model(
        model=model_no_umap,
        test_loader=test_loader,
        return_embeddings=True,
        return_predictions=True,
    )
    
    print(f"测试准确率: {results_no_umap.get('accuracy', 0):.2%}")
    print(f"测试损失: {results_no_umap.get('loss', 0):.4f}")
    
    print("\n" + "-" * 70)
    print("评估ResNet-UMAP分类器")
    print("-" * 70)
    
    results_with_umap = evaluate_model(
        model=model_with_umap,
        test_loader=test_loader,
        return_embeddings=True,
        return_predictions=True,
    )
    
    print(f"测试准确率: {results_with_umap.get('accuracy', 0):.2%}")
    print(f"测试损失: {results_with_umap.get('loss', 0):.4f}")
    
    print("\n--- 步骤4: 可视化训练过程 ---")
    
    try:
        import matplotlib
        
        print("\n绘制纯ResNet训练历史...")
        plot_training_history(history_no_umap, save_path='./classification_demo_checkpoints/history_no_umap.png')
        
        print("\n绘制ResNet-UMAP训练历史...")
        plot_training_history(history_with_umap, save_path='./classification_demo_checkpoints/history_with_umap.png')
        
    except ImportError:
        print("\nmatplotlib未安装，跳过可视化")
    
    print("\n--- 步骤5: 比较结果 ---")
    
    print("\n" + "=" * 70)
    print("结果对比")
    print("=" * 70)
    
    print(f"\n{'指标':<20} {'纯ResNet':<15} {'ResNet-UMAP':<15}")
    print(f"{'-'*20} {'-'*15} {'-'*15}")
    
    acc_no_umap = results_no_umap.get('accuracy', 0)
    acc_with_umap = results_with_umap.get('accuracy', 0)
    print(f"{'测试准确率':<20} {acc_no_umap:.2%}          {acc_with_umap:.2%}")
    
    loss_no_umap = results_no_umap.get('loss', 0)
    loss_with_umap = results_with_umap.get('loss', 0)
    print(f"{'测试损失':<20} {loss_no_umap:.4f}          {loss_with_umap:.4f}")
    
    final_train_acc_no_umap = history_no_umap['train_acc'][-1] if history_no_umap['train_acc'] else 0
    final_train_acc_with_umap = history_with_umap['train_acc'][-1] if history_with_umap['train_acc'] else 0
    print(f"{'最终训练准确率':<20} {final_train_acc_no_umap:.2%}          {final_train_acc_with_umap:.2%}")
    
    print("\n" + "=" * 70)
    print("示例完成！")
    print("=" * 70)
    
    print("""
    总结:
    1. 纯ResNet分类器: 直接使用分类损失
    2. ResNet-UMAP分类器: 分类损失 + UMAP损失
    
    UMAP损失的作用:
    - 使同类样本在嵌入空间中聚集
    - 使不同类样本在嵌入空间中分离
    - 可以提高分类性能（取决于具体任务）
    """)
    
    return {
        'model_no_umap': model_no_umap,
        'model_with_umap': model_with_umap,
        'history_no_umap': history_no_umap,
        'history_with_umap': history_with_umap,
        'results_no_umap': results_no_umap,
        'results_with_umap': results_with_umap,
    }


if __name__ == '__main__':
    demo_classification()
