import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict, Any, Union
from dataclasses import dataclass
import warnings


@dataclass
class ParametricUMAPConfig:
    """参数化UMAP配置"""
    n_components: int = 2
    n_neighbors: int = 15
    min_dist: float = 0.1
    spread: float = 1.0
    a: Optional[float] = None
    b: Optional[float] = None
    negative_sample_rate: int = 5
    repulsion_strength: float = 1.0
    batch_size: int = 256
    hidden_dims: Tuple[int, ...] = (512, 256)
    dropout_rate: float = 0.1
    use_batch_norm: bool = True


def find_ab_params(spread: float, min_dist: float) -> Tuple[float, float]:
    """
    计算UMAP的a和b参数
    
    这些参数控制低维空间中相似度曲线的形状
    
    参数:
        spread: 扩散参数
        min_dist: 最小距离参数
    
    返回:
        (a, b): UMAP参数
    """
    from scipy.optimize import curve_fit
    
    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))
    
    xv = np.linspace(0, spread * 3, 300)
    yv = np.zeros(xv.shape)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    
    params, _ = curve_fit(curve, xv, yv)
    return params[0], params[1]


class UMAPEncoder(nn.Module):
    """
    参数化UMAP编码器
    
    神经网络学习从高维特征到低维嵌入的映射
    
    架构:
    输入 -> 隐藏层1 -> 隐藏层2 -> ... -> 输出（低维嵌入）
    """
    
    def __init__(
        self,
        input_dim: int,
        n_components: int = 2,
        hidden_dims: Tuple[int, ...] = (512, 256),
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
    ):
        """
        初始化UMAP编码器
        
        参数:
            input_dim: 输入特征维度
            n_components: 输出嵌入维度
            hidden_dims: 隐藏层维度
            dropout_rate: Dropout率
            use_batch_norm: 是否使用BatchNorm
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.n_components = n_components
        self.hidden_dims = hidden_dims
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, n_components))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 高维特征，形状为 (batch_size, input_dim)
        
        返回:
            低维嵌入，形状为 (batch_size, n_components)
        """
        return self.network(x)


class UMAPLoss(nn.Module):
    """
    UMAP损失函数
    
    基于UMAP论文中的交叉熵损失：
    - 吸引项：保持高维空间中相近的点在低维空间中也相近
    - 排斥项：保持高维空间中远离的点在低维空间中也远离
    
    参考:
    Leland McInnes, John Healy, James Melville.
    "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction".
    arXiv:1802.03426, 2018.
    """
    
    def __init__(
        self,
        a: float,
        b: float,
        negative_sample_rate: int = 5,
        repulsion_strength: float = 1.0,
        eps: float = 1e-8,
    ):
        """
        初始化UMAP损失函数
        
        参数:
            a: UMAP参数a
            b: UMAP参数b
            negative_sample_rate: 负样本采样率（每个正样本对应多少负样本）
            repulsion_strength: 排斥项强度
            eps: 数值稳定性常数
        """
        super().__init__()
        
        self.a = a
        self.b = b
        self.negative_sample_rate = negative_sample_rate
        self.repulsion_strength = repulsion_strength
        self.eps = eps
        
    def _low_dim_similarity(
        self, 
        distances: torch.Tensor
    ) -> torch.Tensor:
        """
        计算低维空间中的相似度
        
        参数:
            distances: 低维空间中的欧氏距离
        
        返回:
            相似度值
        """
        return 1.0 / (1.0 + self.a * distances ** (2 * self.b))
    
    def forward(
        self,
        embedding: torch.Tensor,
        graph: torch.Tensor,
        epoch_per_sample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算UMAP损失
        
        参数:
            embedding: 低维嵌入，形状为 (batch_size, n_components)
            graph: 高维相似度图，形状为 (batch_size, batch_size) 或稀疏表示
                   或最近邻索引，形状为 (batch_size, n_neighbors)
            epoch_per_sample: 每个样本已处理的epoch数（用于边缘权重衰减）
        
        返回:
            损失值
        """
        batch_size = embedding.shape[0]
        device = embedding.device
        
        if graph.dim() == 2 and graph.shape[0] == graph.shape[1]:
            return self._dense_graph_loss(embedding, graph, epoch_per_sample)
        else:
            return self._sparse_graph_loss(embedding, graph, epoch_per_sample)
    
    def _dense_graph_loss(
        self,
        embedding: torch.Tensor,
        graph: torch.Tensor,
        epoch_per_sample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        基于稠密图的损失计算
        """
        batch_size = embedding.shape[0]
        
        distances = torch.cdist(embedding, embedding, p=2)
        
        similarity = self._low_dim_similarity(distances)
        
        graph = graph.clamp(0, 1)
        
        attract_loss = -graph * torch.log(similarity + self.eps)
        
        repel_graph = (1 - graph)
        repel_similarity = 1 - similarity
        repel_loss = -repel_graph * torch.log(repel_similarity + self.eps) * self.repulsion_strength
        
        diag_mask = torch.eye(batch_size, device=embedding.device, dtype=torch.bool)
        attract_loss = attract_loss.masked_fill(diag_mask, 0)
        repel_loss = repel_loss.masked_fill(diag_mask, 0)
        
        total_loss = (attract_loss + repel_loss).sum() / (batch_size * (batch_size - 1))
        
        return total_loss
    
    def _sparse_graph_loss(
        self,
        embedding: torch.Tensor,
        neighbor_indices: torch.Tensor,
        epoch_per_sample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        基于稀疏最近邻图的损失计算（更高效）
        
        参数:
            embedding: 低维嵌入
            neighbor_indices: 最近邻索引，形状为 (batch_size, n_neighbors)
        """
        batch_size = embedding.shape[0]
        n_neighbors = neighbor_indices.shape[1]
        
        attract_loss = torch.tensor(0.0, device=embedding.device)
        repel_loss = torch.tensor(0.0, device=embedding.device)
        
        for i in range(batch_size):
            anchor = embedding[i:i+1]
            
            positive_indices = neighbor_indices[i]
            positives = embedding[positive_indices]
            
            pos_distances = torch.cdist(anchor, positives, p=2)[0]
            pos_similarity = self._low_dim_similarity(pos_distances)
            attract_loss = attract_loss + (-torch.log(pos_similarity + self.eps)).sum()
            
            n_negatives = n_neighbors * self.negative_sample_rate
            neg_indices = torch.randint(
                0, batch_size, (n_negatives,),
                device=embedding.device
            )
            negatives = embedding[neg_indices]
            
            neg_distances = torch.cdist(anchor, negatives, p=2)[0]
            neg_similarity = 1 - self._low_dim_similarity(neg_distances)
            repel_loss = repel_loss + (-torch.log(neg_similarity + self.eps)).sum() * self.repulsion_strength
        
        total_loss = (attract_loss + repel_loss) / (batch_size * n_neighbors)
        
        return total_loss


class ParametricUMAPLayer(nn.Module):
    """
    参数化UMAP层（可微分，可端到端训练）
    
    这是核心组件，可以插入到ResNet后面进行端到端训练
    
    特性:
    1. 可微分：损失函数完全可微分，可以反向传播
    2. 灵活：可以单独使用，也可以与其他网络组合
    3. 高效：支持稀疏图计算
    
    使用方法:
    ```python
    # 作为独立模块
    umap_layer = ParametricUMAPLayer(input_dim=2048, n_components=2)
    
    # 与ResNet组合
    resnet = get_resnet_encoder('resnet50')
    model = nn.Sequential(resnet, umap_layer)
    ```
    """
    
    def __init__(
        self,
        input_dim: int,
        n_components: int = 2,
        hidden_dims: Tuple[int, ...] = (512, 256),
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: Optional[float] = None,
        b: Optional[float] = None,
        negative_sample_rate: int = 5,
        repulsion_strength: float = 1.0,
        n_neighbors: int = 15,
    ):
        """
        初始化参数化UMAP层
        
        参数:
            input_dim: 输入特征维度
            n_components: 输出嵌入维度
            hidden_dims: 隐藏层维度
            dropout_rate: Dropout率
            use_batch_norm: 是否使用BatchNorm
            min_dist: UMAP最小距离参数
            spread: UMAP扩散参数
            a: 可选的UMAP参数a（如果为None则自动计算）
            b: 可选的UMAP参数b（如果为None则自动计算）
            negative_sample_rate: 负样本采样率
            repulsion_strength: 排斥项强度
            n_neighbors: 最近邻数量
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        
        if a is None or b is None:
            self.a, self.b = find_ab_params(spread, min_dist)
        else:
            self.a = a
            self.b = b
        
        self.encoder = UMAPEncoder(
            input_dim=input_dim,
            n_components=n_components,
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
        )
        
        self.umap_loss = UMAPLoss(
            a=self.a,
            b=self.b,
            negative_sample_rate=negative_sample_rate,
            repulsion_strength=repulsion_strength,
        )
        
        self._neighbor_cache: Optional[Dict[int, torch.Tensor]] = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播（仅嵌入，不计算损失）
        
        参数:
            x: 高维特征，形状为 (batch_size, input_dim)
        
        返回:
            低维嵌入，形状为 (batch_size, n_components)
        """
        return self.encoder(x)
    
    def compute_loss(
        self,
        x: torch.Tensor,
        graph: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算嵌入和UMAP损失
        
        参数:
            x: 高维特征
            graph: 稠密相似度图（可选）
            neighbor_indices: 最近邻索引（可选，更高效）
        
        返回:
            (embedding, loss): 低维嵌入和损失值
        """
        embedding = self.encoder(x)
        
        if graph is None and neighbor_indices is None:
            neighbor_indices = self._compute_nearest_neighbors(x)
        
        if graph is not None:
            loss = self.umap_loss(embedding, graph)
        else:
            loss = self.umap_loss(embedding, neighbor_indices)
        
        return embedding, loss
    
    def _compute_nearest_neighbors(
        self,
        x: torch.Tensor,
        n_neighbors: Optional[int] = None,
    ) -> torch.Tensor:
        """
        计算最近邻（用于UMAP损失）
        
        参数:
            x: 特征张量
            n_neighbors: 最近邻数量
        
        返回:
            最近邻索引，形状为 (batch_size, n_neighbors)
        """
        n_neighbors = n_neighbors or self.n_neighbors
        batch_size = x.shape[0]
        
        if batch_size <= n_neighbors:
            n_neighbors = batch_size - 1
        
        distances = torch.cdist(x, x, p=2)
        
        distances.fill_diagonal_(float('inf'))
        
        _, indices = torch.topk(distances, k=n_neighbors, dim=1, largest=False)
        
        return indices


class UMAPWithClassifier(nn.Module):
    """
    UMAP与分类器结合的模型
    
    同时进行：
    1. UMAP降维（无监督/自监督）
    2. 分类（监督）
    
    损失函数 = 分类损失 + λ * UMAP损失
    
    这种方法的优势:
    - 利用标签信息指导降维
    - 降维特征更具判别力
    - 可以进行多任务学习
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        input_dim: int,
        n_classes: int,
        n_components: int = 2,
        hidden_dims: Tuple[int, ...] = (512, 256),
        umap_weight: float = 0.1,
        classifier_hidden_dims: Tuple[int, ...] = (256, 128),
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        **umap_kwargs
    ):
        """
        初始化UMAP+分类器模型
        
        参数:
            encoder: 特征编码器（如ResNet）
            input_dim: 编码器输出维度
            n_classes: 类别数
            n_components: UMAP嵌入维度
            hidden_dims: UMAP编码器隐藏层
            umap_weight: UMAP损失权重
            classifier_hidden_dims: 分类器隐藏层
            dropout_rate: Dropout率
            use_batch_norm: 是否使用BatchNorm
            **umap_kwargs: 其他UMAP参数
        """
        super().__init__()
        
        self.encoder = encoder
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.n_components = n_components
        self.umap_weight = umap_weight
        
        self.parametric_umap = ParametricUMAPLayer(
            input_dim=input_dim,
            n_components=n_components,
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            **umap_kwargs
        )
        
        classifier_layers = []
        prev_dim = n_components
        
        for hidden_dim in classifier_hidden_dims:
            classifier_layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                classifier_layers.append(nn.BatchNorm1d(hidden_dim))
            classifier_layers.append(nn.ReLU())
            if dropout_rate > 0:
                classifier_layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        classifier_layers.append(nn.Linear(prev_dim, n_classes))
        self.classifier = nn.Sequential(*classifier_layers)
        
        self.classification_loss = nn.CrossEntropyLoss()
        
    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        参数:
            x: 输入图像
            return_embedding: 是否返回UMAP嵌入
        
        返回:
            如果return_embedding=False: 分类logits
            如果return_embedding=True: (logits, embedding)
        """
        features = self.encoder(x)
        embedding = self.parametric_umap(features)
        logits = self.classifier(embedding)
        
        if return_embedding:
            return logits, embedding
        else:
            return logits
    
    def compute_loss(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        use_umap_loss: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算总损失
        
        参数:
            x: 输入图像
            labels: 类别标签
            use_umap_loss: 是否使用UMAP损失
        
        返回:
            (total_loss, loss_dict): 总损失和各组件损失
        """
        features = self.encoder(x)
        
        logits, umap_loss = self.parametric_umap.compute_loss(features)
        
        embedding = self.parametric_umap(features)
        logits = self.classifier(embedding)
        
        class_loss = self.classification_loss(logits, labels)
        
        if use_umap_loss:
            total_loss = class_loss + self.umap_weight * umap_loss
        else:
            total_loss = class_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'classification': class_loss.item(),
            'umap': umap_loss.item() if use_umap_loss else 0.0,
        }
        
        return total_loss, loss_dict
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测类别
        
        参数:
            x: 输入图像
        
        返回:
            预测类别
        """
        self.eval()
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
    
    @torch.no_grad()
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取UMAP嵌入
        
        参数:
            x: 输入图像
        
        返回:
            UMAP低维嵌入
        """
        self.eval()
        features = self.encoder(x)
        return self.parametric_umap(features)


class ContrastiveUMAPLoss(nn.Module):
    """
    对比UMAP损失
    
    使用对比学习的思想来增强UMAP的判别力
    
    特别适合:
    - 无标签数据的自监督学习
    - 少样本学习
    - 域适应
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        a: float = 1.0,
        b: float = 1.0,
    ):
        """
        初始化对比UMAP损失
        
        参数:
            temperature: 温度参数
            a, b: UMAP曲线参数
        """
        super().__init__()
        self.temperature = temperature
        self.a = a
        self.b = b
        
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算对比UMAP损失
        
        参数:
            z1: 第一视图的嵌入
            z2: 第二视图的嵌入
        
        返回:
            损失值
        """
        batch_size = z1.shape[0]
        
        z = torch.cat([z1, z2], dim=0)
        
        distances = torch.cdist(z, z, p=2)
        similarity = 1.0 / (1.0 + self.a * distances ** (2 * self.b))
        
        similarity = similarity / self.temperature
        
        labels = torch.arange(batch_size, device=z1.device)
        labels = torch.cat([labels + batch_size, labels])
        
        diag_mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        similarity = similarity.masked_fill(diag_mask, float('-inf'))
        
        loss = F.cross_entropy(similarity, labels)
        
        return loss
