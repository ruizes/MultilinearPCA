"""
ResNet-UMAP 基础使用示例

这个示例展示了如何：
1. 创建ResNet-UMAP模型
2. 使用合成数据进行训练
3. 提取降维后的特征
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple


def generate_synthetic_data(
    n_samples: int = 1000,
    n_classes: int = 10,
    image_size: Tuple[int, int] = (64, 64),
    n_channels: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    生成合成图像数据
    
    参数:
        n_samples: 样本数
        n_classes: 类别数
        image_size: 图像尺寸
        n_channels: 通道数
    
    返回:
        (images, labels): 图像和标签张量
    """
    images = torch.randn(n_samples, n_channels, image_size[0], image_size[1])
    
    labels = torch.randint(0, n_classes, (n_samples,))
    
    for cls in range(n_classes):
        mask = labels == cls
        n_cls = mask.sum().item()
        if n_cls > 0:
            images[mask] += cls * 0.1
    
    images = torch.clamp(images, 0, 1)
    
    return images, labels


def demo_basic_usage():
    """
    基础使用示例
    """
    print("=" * 70)
    print("ResNet-UMAP 基础使用示例")
    print("=" * 70)
    
    print("\n--- 步骤1: 生成合成数据 ---")
    n_samples = 1000
    n_classes = 10
    image_size = (64, 64)
    
    images, labels = generate_synthetic_data(
        n_samples=n_samples,
        n_classes=n_classes,
        image_size=image_size
    )
    
    print(f"图像形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
    print(f"类别数: {n_classes}")
    
    dataset = TensorDataset(images, labels)
    train_size = int(0.8 * n_samples)
    val_size = n_samples - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\n训练批次: {len(train_loader)}")
    print(f"验证批次: {len(val_loader)}")
    
    print("\n--- 步骤2: 创建ResNet-UMAP降维模型 ---")
    
    from resnet_umap import ResNetUMAPReducer, ResNetUMAPConfig
    
    config = ResNetUMAPConfig(
        resnet_version='resnet18',
        pretrained=False,
        n_components=2,
        umap_hidden_dims=(512, 256),
        min_dist=0.1,
        dropout_rate=0.1,
    )
    
    model = ResNetUMAPReducer(config=config)
    
    print(f"模型配置:")
    print(f"  ResNet版本: {config.resnet_version}")
    print(f"  输出维度: {config.n_components}")
    print(f"  UMAP隐藏层: {config.umap_hidden_dims}")
    
    print("\n--- 步骤3: 测试前向传播 ---")
    
    model.eval()
    with torch.no_grad():
        sample_images = images[:4]
        embeddings = model(sample_images)
        
        print(f"输入图像形状: {sample_images.shape}")
        print(f"输出嵌入形状: {embeddings.shape}")
        print(f"嵌入示例:\n{embeddings}")
    
    print("\n--- 步骤4: 创建分类模型 ---")
    
    from resnet_umap import ResNetUMAPClassifier
    
    classifier = ResNetUMAPClassifier(
        n_classes=n_classes,
        config=ResNetUMAPConfig(
            resnet_version='resnet18',
            pretrained=False,
            n_components=16,
            umap_loss_weight=0.1,
            dropout_rate=0.1,
        )
    )
    
    print(f"\n分类模型配置:")
    print(f"  类别数: {n_classes}")
    print(f"  UMAP嵌入维度: {classifier.config.n_components}")
    print(f"  UMAP损失权重: {classifier.config.umap_loss_weight}")
    
    print("\n--- 步骤5: 测试分类模型前向传播 ---")
    
    classifier.eval()
    with torch.no_grad():
        logits, embeddings = classifier(sample_images, return_embedding=True)
        
        print(f"输入图像形状: {sample_images.shape}")
        print(f"分类logits形状: {logits.shape}")
        print(f"UMAP嵌入形状: {embeddings.shape}")
        
        predictions = torch.argmax(logits, dim=1)
        print(f"预测类别: {predictions.numpy()}")
    
    print("\n--- 步骤6: 训练分类模型（示例） ---")
    
    from resnet_umap import TrainingConfig, train_resnet_umap
    
    train_config = TrainingConfig(
        epochs=5,
        batch_size=32,
        learning_rate=1e-3,
        use_umap_loss=True,
        umap_loss_weight=0.1,
        eval_interval=1,
        save_best_only=False,
        save_dir='./demo_checkpoints',
        experiment_name='demo_resnet_umap',
    )
    
    print(f"\n训练配置:")
    print(f"  Epochs: {train_config.epochs}")
    print(f"  学习率: {train_config.learning_rate}")
    print(f"  使用UMAP损失: {train_config.use_umap_loss}")
    print(f"  UMAP损失权重: {train_config.umap_loss_weight}")
    
    print("\n开始训练...")
    history = train_resnet_umap(
        model=classifier,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
    )
    
    print("\n训练历史:")
    print(f"  训练损失: {history['train_loss']}")
    print(f"  训练准确率: {history['train_acc']}")
    print(f"  验证损失: {history['val_loss']}")
    print(f"  验证准确率: {history['val_acc']}")
    
    print("\n--- 步骤7: 模型评估 ---")
    
    from resnet_umap import evaluate_model
    
    results = evaluate_model(
        model=classifier,
        test_loader=val_loader,
        return_embeddings=True,
        return_predictions=True,
    )
    
    print(f"\n评估结果:")
    print(f"  测试损失: {results.get('loss', 'N/A'):.4f}")
    print(f"  测试准确率: {results.get('accuracy', 'N/A'):.2%}")
    
    if 'embeddings' in results:
        print(f"  嵌入形状: {results['embeddings'].shape}")
    
    print("\n--- 步骤8: 保存和加载模型 ---")
    
    save_path = './demo_checkpoints/demo_model.pt'
    
    torch.save({
        'model_state_dict': classifier.state_dict(),
        'config': {
            'n_classes': n_classes,
            'resnet_version': 'resnet18',
            'n_components': 16,
        }
    }, save_path)
    
    print(f"\n模型已保存到: {save_path}")
    
    loaded_checkpoint = torch.load(save_path)
    new_classifier = ResNetUMAPClassifier(
        n_classes=n_classes,
        config=ResNetUMAPConfig(
            resnet_version='resnet18',
            pretrained=False,
            n_components=16,
        )
    )
    new_classifier.load_state_dict(loaded_checkpoint['model_state_dict'])
    
    print("模型已成功加载！")
    
    print("\n" + "=" * 70)
    print("示例完成！")
    print("=" * 70)
    
    return classifier, history, results


if __name__ == '__main__':
    demo_basic_usage()
