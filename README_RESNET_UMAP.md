# ResNet-UMAP 深度学习降维框架

将UMAP算法集成到ResNet神经网络中，在编码器提取特征后对特征进行降维。

## 项目概述

本项目实现了多种将UMAP与深度学习结合的方法：

### 1. 端到端参数化UMAP（核心创新）
- **可微分的UMAP层**：可以与ResNet一起端到端训练
- **多任务学习**：同时优化分类损失和UMAP损失
- **损失函数**：
  - 分类损失：交叉熵
  - UMAP损失：基于高维和低维相似度的交叉熵

### 2. 两阶段方法（稳定可靠）
- **阶段1**：训练ResNet提取特征
- **阶段2**：使用UMAP进行离线降维
- **优势**：利用成熟的UMAP算法，稳定可靠

### 3. 混合模型（灵活配置）
- **ResNetUMAPClassifier**：分类 + UMAP降维
- **ResNetUMAPReducer**：纯降维（无分类头）
- **ResNetUMAPContrastive**：对比学习（自监督）

## 架构设计

```
输入图像
    ↓
┌─────────────────┐
│   ResNet编码器  │  ← 提取深度学习特征
│  (可冻结/微调)  │
└─────────────────┘
    ↓
  高维特征 (如 512维)
    ↓
┌─────────────────┐
│  参数化UMAP层   │  ← 可微分的降维
│  (神经网络)     │
└─────────────────┘
    ↓
  低维嵌入 (如 2/16/64维)
    ↓
┌─────────────────┐     ┌─────────────────┐
│    分类头       │  或  │   直接用于      │
│  (可选)         │     │   可视化/降维    │
└─────────────────┘     └─────────────────┘
```

## 损失函数设计

### 总损失 = 分类损失 + λ × UMAP损失

### 1. 分类损失
```python
classification_loss = CrossEntropyLoss(logits, labels)
```

### 2. UMAP损失（核心）

UMAP损失基于高维和低维空间的相似度匹配：

#### 高维相似度（模糊集）
```
Q_ij = 1 / (1 + a × d_ij^(2b))
```
其中 `d_ij` 是高维空间中的欧氏距离，`a, b` 是UMAP曲线参数。

#### 低维相似度（t-分布）
```
P_ij = 1 / (1 + a × z_ij^(2b))
```
其中 `z_ij` 是低维嵌入空间中的欧氏距离。

#### 交叉熵损失
```
UMAP_loss = -∑[Q_ij × log(P_ij) + (1-Q_ij) × log(1-P_ij)]
```

### 3. 负样本采样
为了提高效率，使用负样本采样：
- 每个正样本对对应 `negative_sample_rate` 个负样本对
- 正样本：高维空间中相近的点
- 负样本：高维空间中远离的点（随机采样）

## 安装

### 基础依赖
```bash
pip install numpy scipy torch torchvision
```

### 完整依赖（包含两阶段UMAP）
```bash
pip install numpy scipy torch torchvision umap-learn scikit-learn matplotlib
```

### 使用requirements.txt
```bash
pip install -r requirements_resnet_umap.txt
```

## 快速开始

### 示例1：端到端ResNet-UMAP分类器

```python
import torch
from resnet_umap import ResNetUMAPClassifier, ResNetUMAPConfig, TrainingConfig

# 1. 创建模型配置
config = ResNetUMAPConfig(
    resnet_version='resnet18',
    pretrained=True,
    n_components=16,
    umap_loss_weight=0.1,
    dropout_rate=0.2,
)

# 2. 创建分类器
model = ResNetUMAPClassifier(
    n_classes=10,
    config=config
)

# 3. 训练配置
train_config = TrainingConfig(
    epochs=50,
    batch_size=32,
    learning_rate=1e-3,
    use_umap_loss=True,
    umap_loss_weight=0.1,
    early_stopping_patience=10,
)

# 4. 训练
from resnet_umap import train_resnet_umap

# 假设 train_loader 和 val_loader 已创建
history = train_resnet_umap(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    config=train_config,
)

# 5. 推理
model.eval()
with torch.no_grad():
    # 获取分类logits
    logits = model(images)
    
    # 获取UMAP嵌入
    logits, embeddings = model(images, return_embedding=True)
```

### 示例2：两阶段方法（推荐用于可视化）

```python
from resnet_umap.examples import demo_two_phase

# 运行完整的两阶段示例
result = demo_two_phase()

# 或手动执行
from resnet_umap import get_resnet_encoder
from torch.utils.data import DataLoader

# 阶段1: 训练ResNet
encoder = get_resnet_encoder('resnet18', pretrained=False, output_dim=512)
# ... 训练编码器 ...

# 阶段2: 提取特征
def extract_features(model, dataloader):
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for x, y in dataloader:
            feat = model(x)
            features.append(feat.cpu().numpy())
            labels.append(y.cpu().numpy())
    return np.concatenate(features), np.concatenate(labels)

train_features, train_labels = extract_features(encoder, train_loader)
test_features, test_labels = extract_features(encoder, test_loader)

# 阶段3: UMAP降维
import umap

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    random_state=42
)

# 监督UMAP（使用标签）
train_embedding = reducer.fit_transform(train_features, y=train_labels)
test_embedding = reducer.transform(test_features)

# 可视化
import matplotlib.pyplot as plt
plt.scatter(train_embedding[:, 0], train_embedding[:, 1], 
            c=train_labels, cmap='tab10', alpha=0.6)
plt.colorbar()
plt.show()
```

### 示例3：纯降维模型（无分类）

```python
from resnet_umap import ResNetUMAPReducer, ResNetUMAPConfig

# 创建纯降维模型
config = ResNetUMAPConfig(
    resnet_version='resnet50',
    pretrained=True,
    n_components=2,
    dropout_rate=0.1,
)

reducer = ResNetUMAPReducer(config=config)

# 训练（使用UMAP损失）
from resnet_umap import TrainingConfig, train_resnet_umap

train_config = TrainingConfig(
    epochs=30,
    learning_rate=1e-4,
    use_umap_loss=True,
    umap_loss_weight=1.0,
)

history = train_resnet_umap(
    model=reducer,
    train_loader=train_loader,
    val_loader=val_loader,
    config=train_config,
)

# 提取嵌入
embeddings = reducer(images)
```

## API参考

### 核心类

#### ResNetUMAPClassifier
分类 + UMAP降维的混合模型

```python
class ResNetUMAPClassifier:
    def __init__(
        self,
        n_classes: int,           # 类别数
        config: ResNetUMAPConfig, # 配置对象
    ):
        pass
    
    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,  # 是否返回UMAP嵌入
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        返回:
            如果 return_embedding=False: logits
            如果 return_embedding=True: (logits, embeddings)
        """
        pass
    
    def compute_loss(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        use_umap_loss: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算总损失
        
        返回:
            (total_loss, {'classification': ..., 'umap': ...})
        """
        pass
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测类别"""
        pass
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取UMAP嵌入"""
        pass
```

#### ResNetUMAPReducer
纯降维模型

```python
class ResNetUMAPReducer:
    def __init__(self, config: ResNetUMAPConfig):
        pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回UMAP嵌入"""
        pass
    
    def compute_loss(
        self,
        x: torch.Tensor,
        graph: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算UMAP损失"""
        pass
```

### 配置类

#### ResNetUMAPConfig
ResNet-UMAP模型配置

```python
@dataclass
class ResNetUMAPConfig:
    resnet_version: str = 'resnet50'      # ResNet版本
    pretrained: bool = True                # 是否使用预训练权重
    freeze_layers: int = 0                 # 冻结层数（-1=全部, 0=不冻结）
    encoder_output_dim: Optional[int] = None  # 编码器输出维度
    
    n_components: int = 2                  # UMAP输出维度
    umap_hidden_dims: Tuple[int, ...] = (512, 256)  # UMAP隐藏层
    min_dist: float = 0.1                  # UMAP最小距离
    spread: float = 1.0                    # UMAP扩散参数
    
    n_classes: Optional[int] = None        # 类别数（分类器用）
    use_classifier: bool = False           # 是否使用分类头
    classifier_hidden_dims: Tuple[int, ...] = (256, 128)
    umap_loss_weight: float = 0.1          # UMAP损失权重
    
    dropout_rate: float = 0.1              # Dropout率
    use_batch_norm: bool = True            # 是否使用BatchNorm
    
    in_channels: int = 3                   # 输入通道数
    use_lightweight_encoder: bool = False  # 是否使用轻量级编码器
```

#### TrainingConfig
训练配置

```python
@dataclass
class TrainingConfig:
    epochs: int = 100                      # 训练轮数
    batch_size: int = 32                   # 批次大小
    learning_rate: float = 1e-3            # 学习率
    weight_decay: float = 1e-4             # 权重衰减
    gradient_clip_val: Optional[float] = 1.0  # 梯度裁剪
    
    use_umap_loss: bool = True             # 是否使用UMAP损失
    umap_loss_weight: float = 0.1          # UMAP损失权重
    
    early_stopping_patience: int = 20      # 早停耐心值
    early_stopping_min_delta: float = 1e-4  # 早停最小变化
    
    scheduler_type: str = 'reduce_on_plateau'  # 学习率调度器类型
    scheduler_factor: float = 0.5          # 学习率衰减因子
    scheduler_patience: int = 10           # 调度器耐心值
    
    log_interval: int = 10                  # 日志间隔
    eval_interval: int = 1                  # 评估间隔
    
    save_best_only: bool = True             # 只保存最佳模型
    save_dir: str = './checkpoints'         # 保存目录
    experiment_name: str = 'resnet_umap'   # 实验名称
    
    device: Optional[str] = None            # 计算设备
```

## 超参数调优指南

### 关键超参数

#### 1. `umap_loss_weight` (UMAP损失权重)
- **作用**：控制UMAP损失和分类损失的平衡
- **推荐范围**：0.01 ~ 1.0
- **调优策略**：
  - 偏重分类：设置较小值（如0.01 ~ 0.1）
  - 偏重可视化：设置较大值（如0.5 ~ 1.0）
  - 平衡：0.1 ~ 0.3

#### 2. `n_components` (UMAP输出维度)
- **作用**：低维嵌入的维度
- **推荐值**：
  - 可视化：2 ~ 3
  - 分类：16 ~ 64
  - 降维：128 ~ 512

#### 3. `min_dist` (UMAP最小距离)
- **作用**：控制低维空间中点的聚集程度
- **推荐范围**：0.001 ~ 0.5
- **效果**：
  - 较小值（如0.001）：点更聚集
  - 较大值（如0.5）：点更分散

#### 4. `umap_hidden_dims` (UMAP隐藏层)
- **作用**：参数化UMAP的神经网络结构
- **推荐值**：
  - 简单任务：(256,)
  - 中等任务：(512, 256)
  - 复杂任务：(1024, 512, 256)

### 调优流程

```python
# 建议的调优顺序
configs = [
    # 基础配置
    {'umap_loss_weight': 0.0, 'n_components': 64},  # 纯分类（基准）
    
    # 测试不同权重
    {'umap_loss_weight': 0.01, 'n_components': 64},
    {'umap_loss_weight': 0.1, 'n_components': 64},
    {'umap_loss_weight': 0.5, 'n_components': 64},
    
    # 测试不同维度
    {'umap_loss_weight': 0.1, 'n_components': 16},
    {'umap_loss_weight': 0.1, 'n_components': 32},
    {'umap_loss_weight': 0.1, 'n_components': 128},
]
```

## 与传统方法对比

### 方法对比

| 方法 | 端到端训练 | 可微分 | 可视化质量 | 分类性能 | 计算效率 |
|------|:----------:|:------:|:----------:|:--------:|:--------:|
| 传统UMAP | ❌ | ❌ | ⭐⭐⭐⭐⭐ | 不适用 | ⭐⭐⭐ |
| PCA | ❌ | ❌ | ⭐⭐ | 不适用 | ⭐⭐⭐⭐⭐ |
| t-SNE | ❌ | ❌ | ⭐⭐⭐⭐ | 不适用 | ⭐ |
| **参数化UMAP** | ✅ | ✅ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **两阶段方法** | ❌ | ❌ | ⭐⭐⭐⭐⭐ | 不适用 | ⭐⭐⭐ |

### 选择建议

#### 使用端到端参数化UMAP的场景：
1. 需要同时进行降维和分类
2. 希望标签信息指导降维
3. 需要端到端优化

#### 使用两阶段方法的场景：
1. 纯可视化任务
2. 探索性数据分析
3. 需要稳定可靠的结果
4. 大规模数据集

## 示例脚本

项目包含完整的示例脚本：

```bash
# 基础使用示例
python -m resnet_umap.examples.basic_usage

# 分类任务示例（比较有无UMAP损失）
python -m resnet_umap.examples.classification_demo

# 可视化示例（比较不同降维方法）
python -m resnet_umap.examples.visualization_demo

# 两阶段方法示例
python -m resnet_umap.examples.two_phase_demo
```

## 目录结构

```
resnet_umap/
├── __init__.py              # 包初始化
├── resnet_encoder.py        # ResNet编码器
├── parametric_umap.py       # 参数化UMAP层和损失
├── hybrid_model.py          # 混合模型（分类+降维）
├── umap_module.py           # 两阶段UMAP模块
├── trainer.py               # 训练器和工具函数
└── examples/
    ├── __init__.py
    ├── basic_usage.py       # 基础使用示例
    ├── classification_demo.py  # 分类任务示例
    ├── visualization_demo.py   # 可视化示例
    └── two_phase_demo.py      # 两阶段方法示例
```

## 注意事项

### 1. 计算资源
- 参数化UMAP需要GPU训练（虽然CPU也可以，但很慢）
- 建议使用CUDA支持的GPU
- 对于大规模数据，考虑使用两阶段方法

### 2. 收敛性
- 参数化UMAP可能需要更多轮次收敛
- 建议使用学习率调度器
- 早停机制可以防止过拟合

### 3. 稳定性
- 端到端方法可能对超参数敏感
- 建议从较小的`umap_loss_weight`开始
- 两阶段方法更稳定可靠

## 引用

如果使用本项目，请引用相关论文：

```bibtex
@article{mcinnes2018umap,
  title={UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction},
  author={McInnes, Leland and Healy, John and Melville, James},
  journal={arXiv preprint arXiv:1802.03426},
  year={2018}
}

@article{he2016deep,
  title={Deep residual learning for image recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  journal={Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages={770--778},
  year={2016}
}
```

## 许可证

与原始MPCA项目保持一致。

## 联系方式

如有问题或建议，欢迎提交Issue或PR。
