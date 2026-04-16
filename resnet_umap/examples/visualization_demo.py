"""
ResNet-UMAP 可视化示例

这个示例展示了如何：
1. 使用ResNet-UMAP进行降维可视化
2. 比较不同降维方法的效果
3. 可视化嵌入空间中的类别分离
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, List
import warnings

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("matplotlib未安装，可视化功能将不可用")


def generate_visualization_data(
    n_samples_per_class: int = 200,
    n_classes: int = 5,
    image_size: Tuple[int, int] = (64, 64),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    生成用于可视化的合成数据
    
    每个类别有明显的视觉特征，便于观察降维效果
    
    参数:
        n_samples_per_class: 每类样本数
        n_classes: 类别数
        image_size: 图像尺寸
    
    返回:
        (images, labels)
    """
    np.random.seed(42)
    torch.manual_seed(42)
    
    n_channels = 3
    n_samples = n_samples_per_class * n_classes
    
    images = torch.zeros(n_samples, n_channels, image_size[0], image_size[1])
    labels = torch.zeros(n_samples, dtype=torch.long)
    
    class_patterns = [
        ('vertical', (0.9, 0.2, 0.2)),
        ('horizontal', (0.2, 0.9, 0.2)),
        ('diagonal', (0.2, 0.2, 0.9)),
        ('circle', (0.9, 0.9, 0.2)),
        ('cross', (0.9, 0.2, 0.9)),
        ('checkerboard', (0.2, 0.9, 0.9)),
    ]
    
    for cls in range(n_classes):
        pattern_type, color = class_patterns[cls % len(class_patterns)]
        
        start_idx = cls * n_samples_per_class
        end_idx = start_idx + n_samples_per_class
        
        labels[start_idx:end_idx] = cls
        
        for idx in range(start_idx, end_idx):
            base = torch.randn(n_channels, image_size[0], image_size[1]) * 0.1
            base = torch.clamp(base + 0.5, 0, 1)
            
            for c in range(n_channels):
                base[c] *= (0.5 + color[c] * 0.5)
            
            if pattern_type == 'vertical':
                stripe_width = np.random.randint(4, 8)
                for col in range(0, image_size[1], stripe_width * 2):
                    for c in range(n_channels):
                        base[c, :, col:col+stripe_width] += 0.3
                        
            elif pattern_type == 'horizontal':
                stripe_width = np.random.randint(4, 8)
                for row in range(0, image_size[0], stripe_width * 2):
                    for c in range(n_channels):
                        base[c, row:row+stripe_width, :] += 0.3
                        
            elif pattern_type == 'diagonal':
                for i in range(image_size[0]):
                    for j in range(image_size[1]):
                        if (i + j) % 8 < 4:
                            for c in range(n_channels):
                                base[c, i, j] += 0.2
                                
            elif pattern_type == 'circle':
                center_h = image_size[0] // 2 + np.random.randint(-10, 10)
                center_w = image_size[1] // 2 + np.random.randint(-10, 10)
                radius = min(image_size) // 4 + np.random.randint(0, 10)
                
                for i in range(image_size[0]):
                    for j in range(image_size[1]):
                        dist = np.sqrt((i - center_h)**2 + (j - center_w)**2)
                        if dist < radius:
                            for c in range(n_channels):
                                base[c, i, j] += 0.3
                                
            elif pattern_type == 'cross':
                center_h = image_size[0] // 2
                center_w = image_size[1] // 2
                thickness = np.random.randint(3, 6)
                
                for c in range(n_channels):
                    base[c, center_h-thickness:center_h+thickness, :] += 0.3
                    base[c, :, center_w-thickness:center_w+thickness] += 0.3
                    
            elif pattern_type == 'checkerboard':
                block_size = np.random.randint(8, 16)
                for i in range(0, image_size[0], block_size):
                    for j in range(0, image_size[1], block_size):
                        if (i // block_size + j // block_size) % 2 == 0:
                            for c in range(n_channels):
                                base[c, i:i+block_size, j:j+block_size] += 0.2
            
            images[idx] = torch.clamp(base, 0, 1)
    
    return images, labels


def visualize_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str = "UMAP Embedding",
    class_names: List[str] = None,
    save_path: str = None,
    show: bool = True,
):
    """
    可视化嵌入
    
    参数:
        embeddings: 嵌入向量，形状为 (n_samples, 2) 或 (n_samples, 3)
        labels: 标签，形状为 (n_samples,)
        title: 图表标题
        class_names: 类别名称
        save_path: 保存路径
        show: 是否显示
    """
    if not MATPLOTLIB_AVAILABLE:
        warnings.warn("matplotlib不可用")
        return None
    
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]
    
    cmap = plt.cm.get_cmap('tab10', n_classes)
    
    fig = plt.figure(figsize=(12, 10))
    
    if embeddings.shape[1] == 2:
        ax = fig.add_subplot(111)
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=[cmap(i)],
                label=class_names[i],
                alpha=0.7,
                s=30,
                edgecolors='white',
                linewidths=0.5
            )
        
        ax.set_xlabel('UMAP Dimension 1', fontsize=12)
        ax.set_ylabel('UMAP Dimension 2', fontsize=12)
        
    elif embeddings.shape[1] == 3:
        from mpl_toolkits.mplot3d import Axes3D
        ax = fig.add_subplot(111, projection='3d')
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1], embeddings[mask, 2],
                c=[cmap(i)],
                label=class_names[i],
                alpha=0.7,
                s=30
            )
        
        ax.set_xlabel('UMAP Dimension 1', fontsize=12)
        ax.set_ylabel('UMAP Dimension 2', fontsize=12)
        ax.set_zlabel('UMAP Dimension 3', fontsize=12)
        
    else:
        raise ValueError("只支持2D或3D嵌入可视化")
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化图已保存到: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig, ax


def compare_embeddings(
    embeddings_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    title: str = "Embedding Comparison",
    class_names: List[str] = None,
    save_path: str = None,
):
    """
    比较多个嵌入方法的效果
    
    参数:
        embeddings_dict: 嵌入字典，键为方法名，值为嵌入数组
        labels: 标签
        title: 标题
        class_names: 类别名称
        save_path: 保存路径
    """
    if not MATPLOTLIB_AVAILABLE:
        warnings.warn("matplotlib不可用")
        return None
    
    n_methods = len(embeddings_dict)
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]
    
    cmap = plt.cm.get_cmap('tab10', n_classes)
    
    n_cols = min(n_methods, 2)
    n_rows = (n_methods + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_rows * n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, (method_name, embeddings) in enumerate(embeddings_dict.items()):
        ax = axes[idx]
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=[cmap(i)],
                label=class_names[i] if idx == 0 else "",
                alpha=0.6,
                s=25
            )
        
        ax.set_title(method_name, fontsize=12)
        ax.set_xlabel('Dimension 1', fontsize=10)
        ax.set_ylabel('Dimension 2', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        if idx == 0:
            ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    
    for idx in range(n_methods, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"比较图已保存到: {save_path}")
    
    plt.show()
    
    return fig, axes


def demo_visualization():
    """
    可视化示例
    """
    print("=" * 70)
    print("ResNet-UMAP 可视化示例")
    print("=" * 70)
    
    if not MATPLOTLIB_AVAILABLE:
        print("\n警告: matplotlib未安装，无法进行可视化")
        print("请运行: pip install matplotlib")
        return None
    
    print("\n--- 步骤1: 生成可视化数据 ---")
    
    n_samples_per_class = 150
    n_classes = 5
    
    print(f"生成 {n_classes} 类，每类 {n_samples_per_class} 个样本...")
    
    images, labels = generate_visualization_data(
        n_samples_per_class=n_samples_per_class,
        n_classes=n_classes,
        image_size=(64, 64)
    )
    
    print(f"数据形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
    print(f"类别分布: {np.bincount(labels.numpy())}")
    
    class_names = [
        "Vertical Stripes",
        "Horizontal Stripes",
        "Diagonal Pattern",
        "Circle Pattern",
        "Cross Pattern"
    ]
    
    print("\n--- 步骤2: 创建ResNet-UMAP模型 ---")
    
    from resnet_umap import ResNetUMAPReducer, ResNetUMAPConfig
    
    config_2d = ResNetUMAPConfig(
        resnet_version='resnet18',
        pretrained=False,
        n_components=2,
        umap_hidden_dims=(256, 128),
        min_dist=0.1,
        dropout_rate=0.1,
    )
    
    model_2d = ResNetUMAPReducer(config=config_2d)
    
    print(f"模型配置:")
    print(f"  ResNet: {config_2d.resnet_version}")
    print(f"  输出维度: {config_2d.n_components}")
    print(f"  最小距离: {config_2d.min_dist}")
    
    print("\n--- 步骤3: 训练模型 ---")
    
    from resnet_umap import TrainingConfig, train_resnet_umap
    from torch.utils.data import DataLoader, TensorDataset
    
    dataset = TensorDataset(images, labels)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    train_config = TrainingConfig(
        epochs=10,
        batch_size=32,
        learning_rate=1e-3,
        use_umap_loss=True,
        umap_loss_weight=0.5,
        eval_interval=1,
        save_dir='./visualization_demo_checkpoints',
        experiment_name='visualization_demo',
    )
    
    print(f"\n训练配置:")
    print(f"  Epochs: {train_config.epochs}")
    print(f"  学习率: {train_config.learning_rate}")
    print(f"  UMAP损失权重: {train_config.umap_loss_weight}")
    
    print("\n开始训练...")
    history = train_resnet_umap(
        model=model_2d,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
    )
    
    print("\n--- 步骤4: 提取嵌入 ---")
    
    from resnet_umap import extract_embeddings
    
    full_loader = DataLoader(TensorDataset(images, labels), batch_size=32, shuffle=False)
    
    print("提取所有样本的嵌入...")
    embeddings, emb_labels = extract_embeddings(model_2d, full_loader)
    
    print(f"嵌入形状: {embeddings.shape}")
    
    print("\n--- 步骤5: 可视化嵌入 ---")
    
    print("绘制UMAP嵌入可视化...")
    visualize_embeddings(
        embeddings=embeddings,
        labels=emb_labels if emb_labels is not None else labels.numpy(),
        title="ResNet-UMAP Embedding of Synthetic Image Data",
        class_names=class_names,
        save_path='./visualization_demo_checkpoints/umap_embedding.png',
        show=False
    )
    
    print("\n--- 步骤6: 与其他降维方法比较 ---")
    
    print("使用PCA降维进行比较...")
    
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        
        images_flat = images.numpy().reshape(images.shape[0], -1)
        
        print("  计算PCA嵌入...")
        pca = PCA(n_components=2, random_state=42)
        pca_embeddings = pca.fit_transform(images_flat)
        
        print("  计算t-SNE嵌入（这可能需要一些时间）...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        tsne_embeddings = tsne.fit_transform(images_flat)
        
        embeddings_dict = {
            'ResNet-UMAP': embeddings,
            'PCA': pca_embeddings,
            't-SNE': tsne_embeddings,
        }
        
        print("\n绘制比较图...")
        compare_embeddings(
            embeddings_dict=embeddings_dict,
            labels=labels.numpy(),
            title="Comparison of Dimensionality Reduction Methods",
            class_names=class_names,
            save_path='./visualization_demo_checkpoints/comparison.png',
        )
        
    except ImportError as e:
        print(f"  sklearn未安装，跳过比较: {e}")
    
    print("\n" + "=" * 70)
    print("可视化示例完成！")
    print("=" * 70)
    
    print("""
    可视化说明:
    1. ResNet-UMAP: 深度学习特征 + UMAP损失
       - 利用ResNet学习有意义的特征
       - UMAP损失使同类聚集、异类分离
    
    2. PCA: 主成分分析
       - 线性降维
       - 保留最大方差
       - 计算快，但可能无法捕捉非线性结构
    
    3. t-SNE: t分布随机邻域嵌入
       - 非线性降维
       - 适合可视化
       - 计算慢，对大规模数据不友好
    
    观察要点:
    - 同类样本是否聚集在一起
    - 不同类是否有明显的边界
    - 是否有异常点
    """)
    
    return {
        'model': model_2d,
        'embeddings': embeddings,
        'labels': labels,
        'history': history,
    }


if __name__ == '__main__':
    demo_visualization()
