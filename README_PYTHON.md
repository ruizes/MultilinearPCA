# MultilinearPCA - Python版本

多线性主成分分析(MPCA)的Python实现，用于张量数据降维，可与深度学习框架（PyTorch/TensorFlow）无缝集成。

## 项目背景

原始项目是基于MATLAB实现的MPCA算法，用于图像和步态数据的降维。本项目将其移植到Python，使其更容易与现代深度学习框架集成。

### 原始论文

```
Haiping Lu, K.N. Plataniotis, and A.N. Venetsanopoulos,
"MPCA: Multilinear Principal Component Analysis of Tensor Objects",
IEEE Transactions on Neural Networks,
Vol. 19, No. 1, Page: 18-39, January 2008.
```

## 主要特性

### 1. 张量操作工具
- `tenmat()`: 张量模式展开（matricization）
- `ttm()`: 张量-矩阵乘法（Tensor-Times-Matrix）
- 支持2阶、3阶、4阶张量

### 2. 核心算法
- **MPCA**: 多线性主成分分析（支持无监督和监督特征排序）
- **MPCALDA**: MPCA + 线性判别分析（监督降维）

### 3. 距离度量
- **MAD**: 改进的角距离（Modified Angular Distance）
- 支持序列级对称匹配（步态识别常用）

### 4. 深度学习集成
- 与PyTorch无缝集成
- 支持MPCA权重增强的神经网络
- 可作为数据预处理或特征提取模块

## 安装

### 基础安装

```bash
pip install numpy scipy
```

### 完整安装（包含深度学习支持）

```bash
pip install numpy scipy torch torchvision scikit-learn matplotlib
```

### 使用requirements.txt

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 基本MPCA使用

```python
import numpy as np
from mpca import MPCA

# 生成合成数据：100个32x32的2D图像
# 数据格式：(height, width, n_samples)
n_samples = 100
data = np.random.rand(32, 32, n_samples)
labels = np.random.randint(0, 10, n_samples)

# 初始化MPCA模型
mpca = MPCA(
    variance_ratio=0.97,  # 保留97%的方差
    max_iter=1             # 迭代次数（建议1）
)

# 训练模型
# labels=None: 无监督学习，按方差排序特征
# labels=labels: 监督学习，按Fisher判别力排序
mpca.fit(data, labels=labels)

# 数据降维
# n_components: 返回的特征维度（从排序后的特征中选择前n个）
features = mpca.transform(data, n_components=100)
print(f"降维后特征形状: {features.shape}")  # (100, 100)

# 获取权重（用于MAD距离度量）
weights = mpca.get_weights(n_components=100)
print(f"权重形状: {weights.shape}")  # (100,)
```

### 2. MPCALDA（监督降维）

```python
from mpca import MPCALDA

# 初始化MPCALDA模型
mpcalda = MPCALDA(
    mpca_variance_ratio=0.97,    # MPCA阶段方差保留率
    mpca_dim_for_lda=200,        # 输入LDA的MPCA特征维度
    max_iter=1                    # 迭代次数
)

# 训练模型（必须提供标签）
mpcalda.fit(data, labels=labels)

# LDA降维（维度最多为 n_classes-1）
lda_features = mpcalda.transform(data)
print(f"LDA降维后特征形状: {lda_features.shape}")  # (100, 9)

# 仅获取MPCA特征（不进行LDA投影）
mpca_features = mpcalda.transform_mpca(data, n_components=100)
```

### 3. 3D张量数据处理

```python
import numpy as np
from mpca import MPCA

# 生成3D张量数据：100个32x22x10的步态序列
# 数据格式：(height, width, frames, n_samples)
data_3d = np.random.rand(32, 22, 10, 100)
labels = np.random.randint(0, 10, 100)

mpca = MPCA(variance_ratio=0.95, max_iter=1)
mpca.fit(data_3d, labels=labels)

features = mpca.transform(data_3d, n_components=200)
print(f"3D数据降维后形状: {features.shape}")  # (100, 200)
```

### 4. 距离度量与分类

```python
from mpca import MADAll, mad_distance

# 计算两个特征向量之间的MAD距离
feat1 = np.random.rand(100)
feat2 = np.random.rand(100)
weights = np.random.rand(100)

dist = mad_distance(feat1, feat2, weights)
print(f"MAD距离: {dist:.4f}")

# 使用MADAll进行分类评估
classifier = MADAll()

train_features = np.random.rand(200, 100)  # 200个训练样本
test_features = np.random.rand(50, 100)     # 50个测试样本
train_labels = np.random.randint(0, 10, 200)
test_labels = np.random.randint(0, 10, 50)

test_dims = [30, 60, 90, 100]
rank1, rank5 = classifier.evaluate(
    train_features=train_features,
    train_labels=train_labels,
    test_features=test_features,
    test_labels=test_labels,
    test_dimensions=test_dims,
    weights=weights,
    use_sequence_matching=False  # 样本级匹配
)

for dim, r1, r5 in zip(test_dims, rank1, rank5):
    print(f"维度={dim}: Rank-1={r1:.2%}, Rank-5={r5:.2%}")
```

## 与PyTorch集成

### 1. 数据预处理

```python
import numpy as np
import torch
import torch.nn as nn
from mpca import MPCA

# 1. 使用MPCA进行数据降维
data = np.random.rand(32, 32, 1000)  # (height, width, n_samples)
labels = np.random.randint(0, 10, 1000)

mpca = MPCA(variance_ratio=0.95, max_iter=1)
mpca.fit(data, labels=labels)

features = mpca.transform(data, n_components=200)
weights = mpca.get_weights(n_components=200)

# 2. 转换为PyTorch张量
X = torch.FloatTensor(features)
y = torch.LongTensor(labels)

# 3. 构建DataLoader
from torch.utils.data import TensorDataset, DataLoader
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
```

### 2. MPCA权重增强的神经网络

```python
class MPCAEnhancedClassifier(nn.Module):
    """
    使用MPCA权重增强的神经网络分类器
    
    在输入层使用MPCA的权重对特征进行加权，
    利用MPCA学到的特征重要性信息。
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, mpca_weights=None):
        super().__init__()
        
        if mpca_weights is not None:
            # 固定的MPCA权重（不参与训练）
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
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        if self.use_weights:
            x = x * self.feature_weights  # MPCA权重增强
        return self.network(x)

# 使用示例
model = MPCAEnhancedClassifier(
    input_dim=200,
    hidden_dim=128,
    output_dim=10,
    mpca_weights=weights  # 传入MPCA权重
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

### 3. 端到端训练示例

```python
def train_model(model, dataloader, criterion, optimizer, n_epochs=50):
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {total_loss:.4f}")

# 训练
train_model(model, dataloader, criterion, optimizer)
```

## 张量操作详解

### 张量模式展开（tenmat）

```python
from mpca import tenmat
import numpy as np

# 3D张量
tensor = np.random.rand(32, 22, 10)

# 模式0展开：形状 (32, 22*10) = (32, 220)
mat_mode0 = tenmat(tensor, mode=0)

# 模式1展开：形状 (22, 32*10) = (22, 320)
mat_mode1 = tenmat(tensor, mode=1)

# 模式2展开：形状 (10, 32*22) = (10, 704)
mat_mode2 = tenmat(tensor, mode=2)
```

### 张量-矩阵乘法（ttm）

```python
from mpca import ttm
import numpy as np

tensor = np.random.rand(32, 22, 10)
matrix = np.random.rand(16, 32)  # 投影矩阵

# 在模式0上相乘
# 结果形状: (16, 22, 10)
result = ttm(tensor, matrix, mode=0)
```

## 运行测试示例

### 1. 2D人脸数据测试

```bash
python -m mpca.examples.test_2d_data
```

### 2. 3D步态数据测试

```bash
python -m mpca.examples.test_3d_data
```

### 3. PyTorch集成测试

```bash
python -m mpca.examples.test_with_pytorch
```

## API参考

### MPCA类

```python
class MPCA:
    def __init__(
        self,
        variance_ratio: float = 0.97,    # 方差保留率
        max_iter: int = 1,                # 最大迭代次数
        random_state: int = None          # 随机种子
    )
    
    def fit(
        self,
        TX: np.ndarray,          # 训练数据张量
        labels: np.ndarray = None  # 标签（None表示无监督）
    ) -> 'MPCA'
    
    def transform(
        self,
        TX: np.ndarray,              # 输入数据
        n_components: int = None     # 返回的特征维度
    ) -> np.ndarray
    
    def fit_transform(...)  # fit + transform
    
    def get_weights(
        self,
        n_components: int = None     # 返回的权重维度
    ) -> np.ndarray
```

### MPCALDA类

```python
class MPCALDA:
    def __init__(
        self,
        mpca_variance_ratio: float = 0.97,   # MPCA方差保留率
        mpca_dim_for_lda: int = 200,          # LDA输入维度
        max_iter: int = 1,                     # 迭代次数
        random_state: int = None               # 随机种子
    )
    
    def fit(
        self,
        TX: np.ndarray,          # 训练数据
        labels: np.ndarray        # 标签（必须提供）
    ) -> 'MPCALDA'
    
    def transform(...)           # MPCA + LDA投影
    def transform_mpca(...)      # 仅MPCA投影
    def get_lda_weights(...)     # 获取LDA权重
```

### 张量工具函数

```python
def tenmat(tensor: np.ndarray, mode: int) -> np.ndarray:
    """张量模式展开"""

def ttm(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """张量-矩阵乘法"""

def mad_distance(
    features_a: np.ndarray,
    features_b: np.ndarray,
    weights: np.ndarray = None
) -> float:
    """MAD距离度量"""
```

## 数据格式说明

### 输入数据格式

MPCA期望的输入数据格式：

| 数据类型 | 张量形状 | 说明 |
|---------|---------|------|
| 2D图像 | (height, width, n_samples) | 最后一维是样本维度 |
| 3D视频/步态 | (height, width, frames, n_samples) | 最后一维是样本维度 |
| 4D医学图像 | (d1, d2, d3, d4, n_samples) | 最后一维是样本维度 |

**关键**: 最后一维必须是样本维度！

### 与深度学习框架的转换

#### PyTorch格式转换

```python
# PyTorch常用格式: (n_samples, channels, height, width)
# 需要转换为MPCA格式: (height, width, n_samples)

import torch
import numpy as np

# PyTorch batch
pytorch_batch = torch.randn(32, 1, 32, 32)  # (N, C, H, W)

# 转换为MPCA格式（假设单通道）
# 1. 移除通道维度
# 2. 交换维度顺序
mpca_data = pytorch_batch.squeeze(1).permute(1, 2, 0).numpy()
# 结果形状: (32, 32, 32) = (height, width, n_samples)

# MPCA处理后转换回PyTorch格式
features = mpca.transform(mpca_data, n_components=100)
pytorch_features = torch.FloatTensor(features)  # (32, 100)
```

## 性能优化建议

### 1. 数据维度选择

```python
# variance_ratio参数控制降维程度
# - 较高值（如0.99）：保留更多信息，但维度较高
# - 较低值（如0.90）：维度较低，但可能丢失信息

mpca = MPCA(variance_ratio=0.95)  # 平衡选择
```

### 2. 迭代次数

```python
# max_iter参数控制迭代次数
# - max_iter=1：推荐值，通常已足够
# - max_iter>1：可能有轻微提升，但计算成本增加

mpca = MPCA(max_iter=1)  # 推荐
```

### 3. 大规模数据处理

```python
# 对于非常大的数据集，可以：
# 1. 分批处理
# 2. 使用降采样的数据进行MPCA训练
# 3. 使用学到的投影矩阵处理全量数据

# 示例：使用子集训练
subset_indices = np.random.choice(n_samples, size=5000, replace=False)
data_subset = data[:, :, subset_indices]

mpca.fit(data_subset, labels=labels[subset_indices])

# 使用学到的投影处理全量数据
all_features = mpca.transform(data)
```

## 与MATLAB版本的差异

### 主要差异

| 特性 | MATLAB版本 | Python版本 |
|-----|-----------|-----------|
| 索引起始 | 1-based | 0-based |
| 张量格式 | 最后一维为样本 | 最后一维为样本（一致） |
| 依赖 | tensor_toolbox 2.1 | numpy, scipy |
| 深度学习集成 | 无 | 支持PyTorch/TensorFlow |

### 代码对比

**MATLAB**:
```matlab
% 2D人脸数据
load FERETC80A45  % fea2D: 32x32x320
testQ = 97;
maxK = 1;
[tUs, odrIdx, TXmean, Wgt] = MPCA(fea2D, gnd, testQ, maxK);
newfea = ttm(tensor(fea2D-repmat(TXmean,[1,1,320])), tUs, 1:2);
```

**Python**:
```python
# 2D人脸数据
# fea2D: (32, 32, 320) - 与MATLAB格式相同
mpca = MPCA(variance_ratio=0.97, max_iter=1)
mpca.fit(fea2D, labels=gnd)
features = mpca.transform(fea2D, n_components=100)
```

## 引用

使用本代码进行研究工作时，请引用原始论文：

```bibtex
@article{lu2008mpca,
  title={MPCA: Multilinear principal component analysis of tensor objects},
  author={Lu, Haiping and Plataniotis, Konstantinos N and Venetsanopoulos, Anastasios N},
  journal={IEEE Transactions on Neural Networks},
  volume={19},
  number={1},
  pages={18--39},
  year={2008},
  publisher={IEEE}
}
```

## 许可证

与原始MATLAB版本保持一致。

## 联系方式

- 原始作者: Haiping LU (hplu@ieee.org)
- Python移植: 本项目
