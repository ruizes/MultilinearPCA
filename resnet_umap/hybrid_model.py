import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict, Any, Union, Callable
from dataclasses import dataclass, field
import warnings

from .resnet_encoder import ResNetEncoder, get_resnet_encoder, LightweightEncoder, ResNetVersion
from .parametric_umap import ParametricUMAPLayer, UMAPWithClassifier, ContrastiveUMAPLoss, find_ab_params


@dataclass
class ResNetUMAPConfig:
    """ResNet-UMAP混合模型配置"""
    resnet_version: str = 'resnet50'
    pretrained: bool = True
    freeze_layers: int = 0
    encoder_output_dim: Optional[int] = None
    
    n_components: int = 2
    umap_hidden_dims: Tuple[int, ...] = (512, 256)
    min_dist: float = 0.1
    spread: float = 1.0
    a: Optional[float] = None
    b: Optional[float] = None
    
    n_classes: Optional[int] = None
    use_classifier: bool = False
    classifier_hidden_dims: Tuple[int, ...] = (256, 128)
    umap_loss_weight: float = 0.1
    
    dropout_rate: float = 0.1
    use_batch_norm: bool = True
    
    in_channels: int = 3
    use_lightweight_encoder: bool = False


class ResNetUMAPReducer(nn.Module):
    """
    ResNet-UMAP降维模型
    
    专门用于降维任务，不包含分类头
    
    架构:
    输入图像 -> ResNet编码器 -> 参数化UMAP -> 低维嵌入
    
    用途:
    - 数据可视化
    - 特征降维
    - 流形学习
    """
    
    def __init__(
        self,
        config: Optional[ResNetUMAPConfig] = None,
        **kwargs
    ):
        """
        初始化ResNet-UMAP降维模型
        
        参数:
            config: 配置对象
            **kwargs: 直接传入的参数（覆盖config）
        """
        super().__init__()
        
        self.config = config or ResNetUMAPConfig()
        
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        if self.config.a is None or self.config.b is None:
            self.config.a, self.config.b = find_ab_params(
                self.config.spread, self.config.min_dist
            )
        
        self._build_model()
        
    def _build_model(self):
        """构建模型"""
        if self.config.use_lightweight_encoder:
            self.encoder = LightweightEncoder(
                in_channels=self.config.in_channels,
                output_dim=self.config.encoder_output_dim or 512,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.config.encoder_output_dim or 512
        else:
            self.encoder = get_resnet_encoder(
                version=self.config.resnet_version,
                pretrained=self.config.pretrained,
                output_dim=self.config.encoder_output_dim,
                freeze_layers=self.config.freeze_layers,
                in_channels=self.config.in_channels,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.encoder.get_feature_dim()
        
        self.umap_layer = ParametricUMAPLayer(
            input_dim=self._encoder_output_dim,
            n_components=self.config.n_components,
            hidden_dims=self.config.umap_hidden_dims,
            dropout_rate=self.config.dropout_rate,
            use_batch_norm=self.config.use_batch_norm,
            min_dist=self.config.min_dist,
            spread=self.config.spread,
            a=self.config.a,
            b=self.config.b,
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入图像，形状为 (batch_size, channels, height, width)
        
        返回:
            低维嵌入，形状为 (batch_size, n_components)
        """
        features = self.encoder(x)
        embedding = self.umap_layer(features)
        return embedding
    
    def compute_loss(
        self,
        x: torch.Tensor,
        graph: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算UMAP损失
        
        参数:
            x: 输入图像
            graph: 可选的稠密相似度图
            neighbor_indices: 可选的最近邻索引
        
        返回:
            (embedding, loss): 嵌入和损失
        """
        features = self.encoder(x)
        embedding, loss = self.umap_layer.compute_loss(
            features, graph=graph, neighbor_indices=neighbor_indices
        )
        return embedding, loss
    
    def get_encoder_features(self, x: torch.Tensor) -> torch.Tensor:
        """获取编码器特征（UMAP之前）"""
        return self.encoder(x)
    
    def freeze_encoder(self):
        """冻结编码器"""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        """解冻编码器"""
        for param in self.encoder.parameters():
            param.requires_grad = True


class ResNetUMAPClassifier(nn.Module):
    """
    ResNet-UMAP分类模型
    
    同时进行降维和分类
    
    架构:
    输入图像 -> ResNet编码器 -> 参数化UMAP -> 低维嵌入 -> 分类器 -> 类别概率
    
    损失函数:
    总损失 = 分类损失 + λ * UMAP损失
    
    优势:
    1. 利用标签信息指导降维
    2. 降维特征更具判别力
    3. 可视化效果更好（同类聚集）
    """
    
    def __init__(
        self,
        n_classes: int,
        config: Optional[ResNetUMAPConfig] = None,
        **kwargs
    ):
        """
        初始化ResNet-UMAP分类模型
        
        参数:
            n_classes: 类别数
            config: 配置对象
            **kwargs: 直接传入的参数
        """
        super().__init__()
        
        self.config = config or ResNetUMAPConfig()
        self.n_classes = n_classes
        self.config.n_classes = n_classes
        self.config.use_classifier = True
        
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        if self.config.a is None or self.config.b is None:
            self.config.a, self.config.b = find_ab_params(
                self.config.spread, self.config.min_dist
            )
        
        self._build_model()
        
    def _build_model(self):
        """构建模型"""
        if self.config.use_lightweight_encoder:
            self.encoder = LightweightEncoder(
                in_channels=self.config.in_channels,
                output_dim=self.config.encoder_output_dim or 512,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.config.encoder_output_dim or 512
        else:
            self.encoder = get_resnet_encoder(
                version=self.config.resnet_version,
                pretrained=self.config.pretrained,
                output_dim=self.config.encoder_output_dim,
                freeze_layers=self.config.freeze_layers,
                in_channels=self.config.in_channels,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.encoder.get_feature_dim()
        
        self.umap_with_classifier = UMAPWithClassifier(
            encoder=self.encoder,
            input_dim=self._encoder_output_dim,
            n_classes=self.n_classes,
            n_components=self.config.n_components,
            hidden_dims=self.config.umap_hidden_dims,
            umap_weight=self.config.umap_loss_weight,
            classifier_hidden_dims=self.config.classifier_hidden_dims,
            dropout_rate=self.config.dropout_rate,
            use_batch_norm=self.config.use_batch_norm,
            min_dist=self.config.min_dist,
            spread=self.config.spread,
            a=self.config.a,
            b=self.config.b,
        )
        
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
        return self.umap_with_classifier(x, return_embedding=return_embedding)
    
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
        return self.umap_with_classifier.compute_loss(x, labels, use_umap_loss)
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测类别"""
        self.eval()
        return self.umap_with_classifier.predict(x)
    
    @torch.no_grad()
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取UMAP嵌入"""
        self.eval()
        return self.umap_with_classifier.get_embedding(x)


class ResNetUMAPContrastive(nn.Module):
    """
    ResNet-UMAP对比学习模型
    
    使用对比学习进行自监督降维
    
    特别适合:
    - 无标签数据
    - 少样本学习
    - 域适应
    
    原理:
    1. 对同一图像进行两种不同的增强
    2. 要求增强后的图像在UMAP嵌入空间中相近
    3. 要求不同图像在UMAP嵌入空间中远离
    """
    
    def __init__(
        self,
        config: Optional[ResNetUMAPConfig] = None,
        temperature: float = 0.1,
        **kwargs
    ):
        """
        初始化对比学习模型
        
        参数:
            config: 配置对象
            temperature: 温度参数
            **kwargs: 其他参数
        """
        super().__init__()
        
        self.config = config or ResNetUMAPConfig()
        self.temperature = temperature
        
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        
        if self.config.a is None or self.config.b is None:
            self.config.a, self.config.b = find_ab_params(
                self.config.spread, self.config.min_dist
            )
        
        self._build_model()
        
    def _build_model(self):
        """构建模型"""
        if self.config.use_lightweight_encoder:
            self.encoder = LightweightEncoder(
                in_channels=self.config.in_channels,
                output_dim=self.config.encoder_output_dim or 512,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.config.encoder_output_dim or 512
        else:
            self.encoder = get_resnet_encoder(
                version=self.config.resnet_version,
                pretrained=self.config.pretrained,
                output_dim=self.config.encoder_output_dim,
                freeze_layers=self.config.freeze_layers,
                in_channels=self.config.in_channels,
                dropout_rate=self.config.dropout_rate,
            )
            self._encoder_output_dim = self.encoder.get_feature_dim()
        
        self.umap_layer = ParametricUMAPLayer(
            input_dim=self._encoder_output_dim,
            n_components=self.config.n_components,
            hidden_dims=self.config.umap_hidden_dims,
            dropout_rate=self.config.dropout_rate,
            use_batch_norm=self.config.use_batch_norm,
            min_dist=self.config.min_dist,
            spread=self.config.spread,
            a=self.config.a,
            b=self.config.b,
        )
        
        self.contrastive_loss = ContrastiveUMAPLoss(
            temperature=self.temperature,
            a=self.config.a,
            b=self.config.b,
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        features = self.encoder(x)
        embedding = self.umap_layer(features)
        return embedding
    
    def compute_contrastive_loss(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算对比损失
        
        参数:
            x1: 第一视图（原始图像或增强1）
            x2: 第二视图（增强2）
        
        返回:
            (loss, z1, z2): 损失和两个视图的嵌入
        """
        z1 = self.forward(x1)
        z2 = self.forward(x2)
        
        loss = self.contrastive_loss(z1, z2)
        
        return loss, z1, z2


class AttentionUMAP(nn.Module):
    """
    注意力增强的UMAP
    
    在降维前使用注意力机制加权特征
    
    优势:
    1. 自动学习重要特征
    2. 可解释性更好
    3. 适合高维特征
    """
    
    def __init__(
        self,
        input_dim: int,
        n_components: int = 2,
        hidden_dims: Tuple[int, ...] = (512, 256),
        attention_type: str = 'channel',  # 'channel', 'spatial', 'both'
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        **umap_kwargs
    ):
        """
        初始化注意力UMAP
        
        参数:
            input_dim: 输入特征维度
            n_components: 输出维度
            hidden_dims: 隐藏层
            attention_type: 注意力类型
            dropout_rate: Dropout率
            use_batch_norm: 是否使用BatchNorm
            **umap_kwargs: UMAP参数
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.n_components = n_components
        self.attention_type = attention_type
        
        if attention_type in ['channel', 'both']:
            self.channel_attention = nn.Sequential(
                nn.Linear(input_dim, input_dim // 16),
                nn.ReLU(),
                nn.Linear(input_dim // 16, input_dim),
                nn.Sigmoid()
            )
        
        self.umap_layer = ParametricUMAPLayer(
            input_dim=input_dim,
            n_components=n_components,
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            **umap_kwargs
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入特征
        
        返回:
            UMAP嵌入
        """
        if self.attention_type in ['channel', 'both']:
            attn_weights = self.channel_attention(x)
            x = x * attn_weights
        
        embedding = self.umap_layer(x)
        
        return embedding
    
    def get_attention_weights(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """
        获取注意力权重（用于分析）
        
        参数:
            x: 输入特征
        
        返回:
            注意力权重
        """
        if self.attention_type in ['channel', 'both']:
            return self.channel_attention(x)
        return None


def get_resnet_umap_reducer(
    n_components: int = 2,
    resnet_version: str = 'resnet50',
    pretrained: bool = True,
    freeze_layers: int = 0,
    **kwargs
) -> ResNetUMAPReducer:
    """
    便捷函数：创建ResNet-UMAP降维模型
    
    参数:
        n_components: 降维后的维度
        resnet_version: ResNet版本
        pretrained: 是否使用预训练权重
        freeze_layers: 冻结层数
        **kwargs: 其他参数
    
    返回:
        ResNetUMAPReducer实例
    """
    config = ResNetUMAPConfig(
        resnet_version=resnet_version,
        pretrained=pretrained,
        freeze_layers=freeze_layers,
        n_components=n_components,
        **kwargs
    )
    return ResNetUMAPReducer(config=config)


def get_resnet_umap_classifier(
    n_classes: int,
    n_components: int = 2,
    resnet_version: str = 'resnet50',
    pretrained: bool = True,
    freeze_layers: int = 0,
    umap_loss_weight: float = 0.1,
    **kwargs
) -> ResNetUMAPClassifier:
    """
    便捷函数：创建ResNet-UMAP分类模型
    
    参数:
        n_classes: 类别数
        n_components: 降维后的维度
        resnet_version: ResNet版本
        pretrained: 是否使用预训练权重
        freeze_layers: 冻结层数
        umap_loss_weight: UMAP损失权重
        **kwargs: 其他参数
    
    返回:
        ResNetUMAPClassifier实例
    """
    config = ResNetUMAPConfig(
        resnet_version=resnet_version,
        pretrained=pretrained,
        freeze_layers=freeze_layers,
        n_components=n_components,
        umap_loss_weight=umap_loss_weight,
        **kwargs
    )
    return ResNetUMAPClassifier(n_classes=n_classes, config=config)
