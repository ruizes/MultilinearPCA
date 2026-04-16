import numpy as np
from typing import Tuple, List, Optional
import sys


def generate_synthetic_data_for_pytorch(
    n_samples: int = 1000,
    image_size: Tuple[int, int] = (32, 32),
    n_classes: int = 10,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成用于PyTorch测试的合成数据
    
    参数:
        n_samples: 样本数
        image_size: 图像尺寸
        n_classes: 类别数
        random_state: 随机种子
    
    返回:
        data: 数据张量，形状为 (height, width, n_samples)
        labels: 标签向量
    """
    np.random.seed(random_state)
    
    height, width = image_size
    data = np.zeros((height, width, n_samples))
    labels = np.zeros(n_samples, dtype=np.int32)
    
    for cls in range(n_classes):
        base_pattern = np.random.randn(height, width) * 0.5 + 0.3 + (cls * 0.05)
        n_samples_per_class = n_samples // n_classes
        start_idx = cls * n_samples_per_class
        end_idx = start_idx + n_samples_per_class
        
        for i, idx in enumerate(range(start_idx, end_idx)):
            noise = np.random.randn(height, width) * 0.1
            data[:, :, idx] = np.clip(base_pattern + noise, 0, 1)
            labels[idx] = cls
    
    return data, labels


def test_pytorch_integration():
    """
    测试MPCA与PyTorch深度学习框架的集成
    
    这个示例展示了如何：
    1. 使用MPCA进行张量数据降维
    2. 将降维后的特征输入到PyTorch神经网络中
    3. 构建端到端的分类管道
    """
    print("=" * 70)
    print("测试: MPCA与PyTorch深度学习框架集成")
    print("=" * 70)
    
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader
        TORCH_AVAILABLE = True
    except ImportError:
        print("\n警告: PyTorch未安装，将跳过PyTorch神经网络测试")
        print("提示: 可以使用 'pip install torch torchvision' 安装PyTorch")
        TORCH_AVAILABLE = False
    
    from mpca import MPCA, MPCALDA
    
    print("\n--- 步骤1: 生成合成数据 ---")
    data, labels = generate_synthetic_data_for_pytorch(
        n_samples=1000,
        image_size=(32, 32),
        n_classes=10
    )
    
    print(f"数据形状: {data.shape} (height, width, n_samples)")
    print(f"标签形状: {labels.shape}")
    print(f"类别数: {len(np.unique(labels))}")
    
    np.random.seed(42)
    n_samples = data.shape[-1]
    permutation = np.random.permutation(n_samples)
    n_train = int(0.8 * n_samples)
    
    train_idx = permutation[:n_train]
    test_idx = permutation[n_train:]
    
    data_train = data[:, :, train_idx]
    labels_train = labels[train_idx]
    
    data_test = data[:, :, test_idx]
    labels_test = labels[test_idx]
    
    print(f"\n训练集: {data_train.shape}")
    print(f"测试集: {data_test.shape}")
    
    print("\n--- 步骤2: 使用MPCA进行张量降维 ---")
    
    mpca = MPCA(
        variance_ratio=0.95,
        max_iter=1
    )
    
    print("训练MPCA模型...")
    mpca.fit(data_train, labels=labels_train)
    
    print(f"原始维度: {data_train.shape[:2]}")
    print(f"MPCA投影维度: {mpca.projected_dims_}")
    
    n_components = 100
    train_features = mpca.transform(data_train, n_components=n_components)
    test_features = mpca.transform(data_test, n_components=n_components)
    weights = mpca.get_weights(n_components=n_components)
    
    print(f"\nMPCA降维后特征形状:")
    print(f"  训练集: {train_features.shape}")
    print(f"  测试集: {test_features.shape}")
    
    if TORCH_AVAILABLE:
        print("\n--- 步骤3: 构建PyTorch神经网络分类器 ---")
        
        class SimpleClassifier(nn.Module):
            """简单的全连接分类器"""
            
            def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.BatchNorm1d(hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden_dim // 2, output_dim)
                )
            
            def forward(self, x):
                return self.network(x)
        
        class MPCAEnhancedClassifier(nn.Module):
            """
            结合MPCA权重的分类器
            
            这个分类器在输入层使用MPCA的权重对特征进行加权，
            利用了MPCA学到的特征重要性信息。
            """
            
            def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                         mpca_weights: Optional[np.ndarray] = None):
                super().__init__()
                
                if mpca_weights is not None:
                    self.feature_weights = nn.Parameter(
                        torch.FloatTensor(mpca_weights).reshape(1, -1),
                        requires_grad=False
                    )
                    self.use_weights = True
                else:
                    self.use_weights = False
                
                self.network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.BatchNorm1d(hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, output_dim)
                )
            
            def forward(self, x):
                if self.use_weights:
                    x = x * self.feature_weights
                return self.network(x)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        X_train = torch.FloatTensor(train_features).to(device)
        y_train = torch.LongTensor(labels_train).to(device)
        
        X_test = torch.FloatTensor(test_features).to(device)
        y_test = torch.LongTensor(labels_test).to(device)
        
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        batch_size = 32
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        input_dim = train_features.shape[1]
        hidden_dim = 128
        output_dim = len(np.unique(labels))
        
        print(f"\n神经网络结构:")
        print(f"  输入层: {input_dim}")
        print(f"  隐藏层1: {hidden_dim}")
        print(f"  隐藏层2: {hidden_dim // 2}")
        print(f"  输出层: {output_dim}")
        
        print("\n--- 步骤4: 训练使用MPCA权重增强的分类器 ---")
        
        model = MPCAEnhancedClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            mpca_weights=weights
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
        
        n_epochs = 50
        print(f"\n训练 {n_epochs} 个epoch...")
        
        for epoch in range(n_epochs):
            model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()
            
            scheduler.step()
            
            if (epoch + 1) % 10 == 0:
                model.eval()
                test_correct = 0
                test_total = 0
                
                with torch.no_grad():
                    for batch_X, batch_y in test_loader:
                        outputs = model(batch_X)
                        _, predicted = outputs.max(1)
                        test_total += batch_y.size(0)
                        test_correct += predicted.eq(batch_y).sum().item()
                
                train_acc = 100. * correct / total
                test_acc = 100. * test_correct / test_total
                avg_loss = train_loss / len(train_loader)
                
                print(f"Epoch [{epoch+1}/{n_epochs}] - "
                      f"Loss: {avg_loss:.4f}, "
                      f"Train Acc: {train_acc:.2f}%, "
                      f"Test Acc: {test_acc:.2f}%")
        
        print("\n--- 步骤5: 对比传统神经网络（无MPCA） ---")
        
        print("\n将原始图像向量化后输入神经网络...")
        
        data_train_flat = data_train.reshape(-1, data_train.shape[-1]).T
        data_test_flat = data_test.reshape(-1, data_test.shape[-1]).T
        
        print(f"原始向量化维度: {data_train_flat.shape}")
        print(f"MPCA降维后维度: {train_features.shape}")
        
        X_train_flat = torch.FloatTensor(data_train_flat).to(device)
        X_test_flat = torch.FloatTensor(data_test_flat).to(device)
        
        train_dataset_flat = TensorDataset(X_train_flat, y_train)
        test_dataset_flat = TensorDataset(X_test_flat, y_test)
        
        train_loader_flat = DataLoader(train_dataset_flat, batch_size=batch_size, shuffle=True)
        test_loader_flat = DataLoader(test_dataset_flat, batch_size=batch_size, shuffle=False)
        
        model_flat = SimpleClassifier(
            input_dim=data_train_flat.shape[1],
            hidden_dim=hidden_dim,
            output_dim=output_dim
        ).to(device)
        
        optimizer_flat = optim.Adam(model_flat.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler_flat = optim.lr_scheduler.StepLR(optimizer_flat, step_size=20, gamma=0.5)
        
        print(f"\n训练原始数据分类器 {n_epochs} 个epoch...")
        
        for epoch in range(n_epochs):
            model_flat.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader_flat:
                optimizer_flat.zero_grad()
                outputs = model_flat(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer_flat.step()
                train_loss += loss.item()
            
            scheduler_flat.step()
        
        model.eval()
        model_flat.eval()
        
        with torch.no_grad():
            mpca_correct = 0
            mpca_total = 0
            for batch_X, batch_y in test_loader:
                outputs = model(batch_X)
                _, predicted = outputs.max(1)
                mpca_total += batch_y.size(0)
                mpca_correct += predicted.eq(batch_y).sum().item()
            
            flat_correct = 0
            flat_total = 0
            for batch_X, batch_y in test_loader_flat:
                outputs = model_flat(batch_X)
                _, predicted = outputs.max(1)
                flat_total += batch_y.size(0)
                flat_correct += predicted.eq(batch_y).sum().item()
        
        mpca_acc = 100. * mpca_correct / mpca_total
        flat_acc = 100. * flat_correct / flat_total
        
        print("\n" + "=" * 70)
        print("结果对比:")
        print("=" * 70)
        print(f"{'方法':<20} {'维度':<10} {'准确率':<10}")
        print(f"{'-'*20} {'-'*10} {'-'*10}")
        print(f"{'原始向量化':<20} {data_train_flat.shape[1]:<10} {flat_acc:.2f}%")
        print(f"{'MPCA降维 + 权重':<20} {train_features.shape[1]:<10} {mpca_acc:.2f}%")
        
        print("\n--- 步骤6: 在线学习场景（MPCA预训练 + 微调）---")
        print("""
        MPCA在深度学习中的典型应用场景：
        
        1. **数据预处理**: 
           - 使用MPCA对高维张量数据进行降维
           - 减少神经网络的输入维度，降低计算成本
           - 保留张量的结构信息
        
        2. **特征工程**:
           - MPCA学到的投影矩阵可以作为特征提取器
           - 权重可以用于特征选择
           - 可以与深度学习特征融合
        
        3. **迁移学习**:
           - 在源域上训练MPCA
           - 将投影矩阵应用到目标域
           - 作为域适应的预处理步骤
        
        4. **小样本学习**:
           - MPCA是无监督/半监督方法
           - 可以在少量标签数据上训练
           - 为神经网络提供更好的初始化
        """)
    
    else:
        print("\n--- 步骤3: 使用传统分类器（无PyTorch） ---")
        
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        
        print("\n使用MPCA降维后的特征:")
        
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(train_features, labels_train)
        knn_pred = knn.predict(test_features)
        knn_acc = accuracy_score(labels_test, knn_pred)
        print(f"  KNN准确率: {knn_acc:.2%}")
        
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(train_features, labels_train)
        rf_pred = rf.predict(test_features)
        rf_acc = accuracy_score(labels_test, rf_pred)
        print(f"  随机森林准确率: {rf_acc:.2%}")
        
        data_train_flat = data_train.reshape(-1, data_train.shape[-1]).T
        data_test_flat = data_test.reshape(-1, data_test.shape[-1]).T
        
        print(f"\n使用原始向量化特征 (维度: {data_train_flat.shape[1]}):")
        
        knn_flat = KNeighborsClassifier(n_neighbors=5)
        knn_flat.fit(data_train_flat, labels_train)
        knn_flat_pred = knn_flat.predict(data_test_flat)
        knn_flat_acc = accuracy_score(labels_test, knn_flat_pred)
        print(f"  KNN准确率: {knn_flat_acc:.2%}")
        
        rf_flat = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_flat.fit(data_train_flat, labels_train)
        rf_flat_pred = rf_flat.predict(data_test_flat)
        rf_flat_acc = accuracy_score(labels_test, rf_flat_pred)
        print(f"  随机森林准确率: {rf_flat_acc:.2%}")
        
        print("\n" + "=" * 70)
        print("结果对比:")
        print("=" * 70)
        print(f"{'方法':<25} {'维度':<10} {'KNN':<10} {'随机森林':<10}")
        print(f"{'-'*25} {'-'*10} {'-'*10} {'-'*10}")
        print(f"{'原始向量化':<25} {data_train_flat.shape[1]:<10} "
              f"{knn_flat_acc:.2%}     {rf_flat_acc:.2%}")
        print(f"{'MPCA降维':<25} {train_features.shape[1]:<10} "
              f"{knn_acc:.2%}     {rf_acc:.2%}")
    
    print("\n" + "=" * 70)
    print("所有测试完成！")
    print("=" * 70)
    
    return None


if __name__ == '__main__':
    test_pytorch_integration()
