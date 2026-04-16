"""
两阶段ResNet-UMAP示例

这个示例展示了如何：
1. 第一阶段：训练ResNet提取特征
2. 第二阶段：使用UMAP进行离线降维

这种方法的优势：
- 稳定可靠（UMAP是成熟的算法）
- 计算效率高（分别优化）
- 适合探索性分析和可视化
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, List
import warnings


def generate_two_phase_data(
    n_samples: int = 2000,
    n_classes: int = 8,
    image_size: Tuple[int, int] = (64, 64),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    生成两阶段方法使用的数据
    
    参数:
        n_samples: 样本数
        n_classes: 类别数
        image_size: 图像尺寸
    
    返回:
        (images, labels)
    """
    np.random.seed(42)
    torch.manual_seed(42)
    
    n_channels = 3
    images = torch.zeros(n_samples, n_channels, image_size[0], image_size[1])
    labels = torch.randint(0, n_classes, (n_samples,))
    
    class_styles = [
        ('bright', 0.8),
        ('dark', 0.3),
        ('high_contrast', 0.5),
        ('blurry', 0.5),
        ('sharp', 0.5),
        ('warm', (0.9, 0.5, 0.3)),
        ('cool', (0.3, 0.5, 0.9)),
        ('neutral', (0.5, 0.5, 0.5)),
    ]
    
    for idx in range(n_samples):
        cls = labels[idx].item()
        style, param = class_styles[cls % len(class_styles)]
        
        base = torch.rand(n_channels, image_size[0], image_size[1])
        
        if style == 'bright':
            base = torch.clamp(base * 1.5, 0, 1)
        elif style == 'dark':
            base = torch.clamp(base * 0.5, 0, 1)
        elif style == 'high_contrast':
            base = torch.where(base > 0.5, 
                              torch.clamp(base * 1.5, 0, 1),
                              torch.clamp(base * 0.7, 0, 1))
        elif style == 'blurry':
            from torch.nn.functional import avg_pool2d
            base = avg_pool2d(base.unsqueeze(0), kernel_size=3, padding=1, stride=1).squeeze(0)
        elif style == 'sharp':
            base = torch.where(base > 0.6, torch.tensor(1.0), 
                              torch.where(base < 0.4, torch.tensor(0.0), base))
        elif isinstance(param, tuple):
            for c in range(3):
                base[c] = base[c] * param[c]
        
        images[idx] = base
    
    return images, labels


def train_resnet_feature_extractor(
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_classes: int,
    epochs: int = 20,
    device: torch.device = None,
) -> nn.Module:
    """
    第一阶段：训练ResNet作为特征提取器
    
    参数:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        n_classes: 类别数
        epochs: 训练轮数
        device: 计算设备
    
    返回:
        训练好的ResNet模型
    """
    from resnet_umap import get_resnet_encoder, ResNetUMAPConfig
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*60}")
    print("第一阶段：训练ResNet特征提取器")
    print(f"{'='*60}")
    
    print(f"\n创建ResNet模型...")
    encoder = get_resnet_encoder(
        version='resnet18',
        pretrained=False,
        output_dim=512,
        freeze_layers=0,
    )
    
    classifier = nn.Sequential(
        encoder,
        nn.ReLU(),
        nn.Linear(512, n_classes)
    ).to(device)
    
    print(f"模型结构:")
    print(f"  编码器输出维度: 512")
    print(f"  分类器输出维度: {n_classes}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)
    
    print(f"\n开始训练，共 {epochs} 个epoch...")
    
    best_acc = 0.0
    best_model_state = None
    
    for epoch in range(epochs):
        classifier.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch in train_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = classifier(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x.size(0)
            _, preds = logits.max(1)
            train_correct += preds.eq(y).sum().item()
            train_total += y.size(0)
        
        train_loss /= train_total
        train_acc = train_correct / train_total
        
        classifier.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x, y = batch
                x, y = x.to(device), y.to(device)
                
                logits = classifier(x)
                loss = criterion(logits, y)
                
                val_loss += loss.item() * x.size(0)
                _, preds = logits.max(1)
                val_correct += preds.eq(y).sum().item()
                val_total += y.size(0)
        
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        scheduler.step(val_acc)
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = classifier.state_dict()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
            print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2%}")
            print(f"  Best Val Acc: {best_acc:.2%}")
    
    if best_model_state:
        classifier.load_state_dict(best_model_state)
    
    print(f"\nResNet训练完成！")
    print(f"最佳验证准确率: {best_acc:.2%}")
    
    return encoder


def extract_features(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从训练好的模型中提取特征
    
    参数:
        model: 模型
        dataloader: 数据加载器
        device: 计算设备
    
    返回:
        (features, labels): 特征和标签
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            x, y = batch
            x = x.to(device)
            
            features = model(x)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(y.cpu().numpy())
    
    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    return features, labels


def phase_two_umap(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: Optional[np.ndarray] = None,
    test_labels: Optional[np.ndarray] = None,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    use_supervised: bool = True,
) -> Dict:
    """
    第二阶段：使用UMAP降维
    
    参数:
        train_features: 训练特征
        train_labels: 训练标签
        test_features: 测试特征（可选）
        test_labels: 测试标签（可选）
        n_components: 降维维度
        n_neighbors: UMAP邻居数
        min_dist: UMAP最小距离
        use_supervised: 是否使用监督UMAP
    
    返回:
        包含嵌入和模型的字典
    """
    print(f"\n{'='*60}")
    print("第二阶段：UMAP降维")
    print(f"{'='*60}")
    
    try:
        import umap
        UMAP_AVAILABLE = True
    except ImportError:
        UMAP_AVAILABLE = False
        print("\n警告: umap-learn未安装")
        print("请运行: pip install umap-learn")
        return None
    
    print(f"\nUMAP配置:")
    print(f"  输出维度: {n_components}")
    print(f"  邻居数: {n_neighbors}")
    print(f"  最小距离: {min_dist}")
    print(f"  监督模式: {'是' if use_supervised else '否'}")
    
    print(f"\n训练UMAP模型...")
    print(f"  训练特征形状: {train_features.shape}")
    
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        verbose=False
    )
    
    if use_supervised and train_labels is not None:
        train_embedding = reducer.fit_transform(train_features, y=train_labels)
    else:
        train_embedding = reducer.fit_transform(train_features)
    
    print(f"  训练嵌入形状: {train_embedding.shape}")
    
    result = {
        'reducer': reducer,
        'train_embedding': train_embedding,
        'train_features': train_features,
        'train_labels': train_labels,
    }
    
    if test_features is not None:
        print(f"\n转换测试数据...")
        print(f"  测试特征形状: {test_features.shape}")
        
        test_embedding = reducer.transform(test_features)
        print(f"  测试嵌入形状: {test_embedding.shape}")
        
        result['test_embedding'] = test_embedding
        result['test_features'] = test_features
        result['test_labels'] = test_labels
    
    print("\nUMAP降维完成！")
    
    return result


def visualize_two_phase_results(
    result: Dict,
    class_names: List[str] = None,
    save_dir: str = './two_phase_demo_checkpoints',
):
    """
    可视化两阶段方法结果
    
    参数:
        result: UMAP结果字典
        class_names: 类别名称
        save_dir: 保存目录
    """
    try:
        import matplotlib.pyplot as plt
        MATPLOTLIB_AVAILABLE = True
    except ImportError:
        MATPLOTLIB_AVAILABLE = False
        print("matplotlib未安装，跳过可视化")
        return
    
    if not MATPLOTLIB_AVAILABLE:
        return
    
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    train_embedding = result['train_embedding']
    train_labels = result['train_labels']
    
    unique_labels = np.unique(train_labels)
    n_classes = len(unique_labels)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]
    
    cmap = plt.cm.get_cmap('tab10', n_classes)
    
    fig, axes = plt.subplots(1, 2 if 'test_embedding' in result else 1, figsize=(14, 6))
    if 'test_embedding' not in result:
        axes = [axes]
    
    ax1 = axes[0]
    for i, label in enumerate(unique_labels):
        mask = train_labels == label
        ax1.scatter(
            train_embedding[mask, 0], train_embedding[mask, 1],
            c=[cmap(i)],
            label=class_names[i],
            alpha=0.7,
            s=30
        )
    ax1.set_title('Train Embedding (UMAP)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('UMAP Dimension 1')
    ax1.set_ylabel('UMAP Dimension 2')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    if 'test_embedding' in result:
        ax2 = axes[1]
        test_embedding = result['test_embedding']
        test_labels = result['test_labels']
        
        for i, label in enumerate(unique_labels):
            mask = test_labels == label
            if np.sum(mask) > 0:
                ax2.scatter(
                    test_embedding[mask, 0], test_embedding[mask, 1],
                    c=[cmap(i)],
                    label=class_names[i],
                    alpha=0.7,
                    s=30
                )
        ax2.set_title('Test Embedding (UMAP)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('UMAP Dimension 1')
        ax2.set_ylabel('UMAP Dimension 2')
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'two_phase_embedding.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n可视化结果已保存到: {save_path}")
    
    plt.show()


def compare_with_pca(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: Optional[np.ndarray] = None,
    n_components: int = 2,
):
    """
    与PCA比较
    
    参数:
        train_features: 训练特征
        train_labels: 训练标签
        test_features: 测试特征
        n_components: 降维维度
    """
    print(f"\n{'='*60}")
    print("与PCA比较")
    print(f"{'='*60}")
    
    try:
        from sklearn.decomposition import PCA
    except ImportError:
        print("sklearn未安装，跳过比较")
        return None
    
    print("\n计算PCA嵌入...")
    
    pca = PCA(n_components=n_components, random_state=42)
    pca_train = pca.fit_transform(train_features)
    
    print(f"  训练嵌入形状: {pca_train.shape}")
    print(f"  解释方差比例: {pca.explained_variance_ratio_}")
    print(f"  总解释方差: {np.sum(pca.explained_variance_ratio_):.2%}")
    
    result = {
        'pca': pca,
        'train_embedding': pca_train,
        'explained_variance_ratio': pca.explained_variance_ratio_,
    }
    
    if test_features is not None:
        pca_test = pca.transform(test_features)
        result['test_embedding'] = pca_test
        print(f"  测试嵌入形状: {pca_test.shape}")
    
    return result


def demo_two_phase():
    """
    两阶段方法示例
    """
    print("=" * 70)
    print("两阶段ResNet-UMAP示例")
    print("=" * 70)
    
    print("""
    两阶段方法流程:
    阶段1: 训练ResNet作为特征提取器
           - 使用分类损失训练
           - 最后一层作为特征提取器
    
    阶段2: 使用UMAP进行离线降维
           - 从ResNet提取所有特征
           - 使用UMAP进行降维和可视化
    
    优势:
    - 稳定可靠（UMAP是成熟算法）
    - 计算效率高
    - 适合探索性分析
    """)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    print("\n--- 步骤1: 准备数据 ---")
    
    n_samples = 2000
    n_classes = 8
    
    print(f"生成 {n_samples} 个样本...")
    images, labels = generate_two_phase_data(
        n_samples=n_samples,
        n_classes=n_classes,
        image_size=(64, 64)
    )
    
    print(f"数据形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
    
    dataset = TensorDataset(images, labels)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)
    test_size = n_samples - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\n数据集划分:")
    print(f"  训练集: {train_size}")
    print(f"  验证集: {val_size}")
    print(f"  测试集: {test_size}")
    
    print("\n--- 步骤2: 第一阶段 - 训练ResNet ---")
    
    encoder = train_resnet_feature_extractor(
        train_loader=train_loader,
        val_loader=val_loader,
        n_classes=n_classes,
        epochs=15,
        device=device
    )
    
    print("\n--- 步骤3: 提取特征 ---")
    
    print("从训练集提取特征...")
    train_features, train_labels = extract_features(encoder, train_loader, device)
    print(f"  训练特征形状: {train_features.shape}")
    
    print("从测试集提取特征...")
    test_features, test_labels = extract_features(encoder, test_loader, device)
    print(f"  测试特征形状: {test_features.shape}")
    
    print("\n--- 步骤4: 第二阶段 - UMAP降维 ---")
    
    umap_result = phase_two_umap(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        use_supervised=True
    )
    
    print("\n--- 步骤5: 与PCA比较 ---")
    
    pca_result = compare_with_pca(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        n_components=2
    )
    
    print("\n--- 步骤6: 可视化结果 ---")
    
    if umap_result:
        class_names = [
            "Bright", "Dark", "High Contrast", "Blurry",
            "Sharp", "Warm", "Cool", "Neutral"
        ]
        
        visualize_two_phase_results(
            result=umap_result,
            class_names=class_names,
            save_dir='./two_phase_demo_checkpoints'
        )
    
    print("\n" + "=" * 70)
    print("两阶段方法示例完成！")
    print("=" * 70)
    
    print("""
    总结:
    
    两阶段方法 vs 端到端方法:
    
    两阶段方法:
    ✅ 稳定可靠（UMAP是成熟算法）
    ✅ 计算效率高（分别优化）
    ✅ 适合探索性分析
    ✅ 可以使用监督UMAP（利用标签）
    ❌ 无法端到端优化
    ❌ 两阶段可能存在信息损失
    
    端到端方法:
    ✅ 可以端到端优化
    ✅ 分类损失和UMAP损失相互促进
    ✅ 更灵活的架构设计
    ❌ 需要调参（UMAP损失权重）
    ❌ 可能不稳定
    
    建议:
    - 数据探索和可视化: 使用两阶段方法
    - 分类任务: 可以尝试端到端方法
    - 大规模数据: 两阶段方法更稳定
    """)
    
    return {
        'encoder': encoder,
        'umap_result': umap_result,
        'pca_result': pca_result,
    }


if __name__ == '__main__':
    demo_two_phase()
