import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, List, Tuple, Dict, Any
from enum import Enum


class ResNetVersion(Enum):
    RESNET18 = 'resnet18'
    RESNET34 = 'resnet34'
    RESNET50 = 'resnet50'
    RESNET101 = 'resnet101'
    RESNET152 = 'resnet152'


class ResNetEncoder(nn.Module):
    """
    ResNet编码器，用于提取图像特征
    
    支持多种ResNet版本，可以选择冻结或微调不同层
    
    特性:
    - 支持多种ResNet版本 (18, 34, 50, 101, 152)
    - 可配置的特征输出维度
    - 支持分层特征提取（多尺度特征）
    - 支持冻结/微调策略
    """
    
    RESNET_FEATURE_DIMS = {
        ResNetVersion.RESNET18: 512,
        ResNetVersion.RESNET34: 512,
        ResNetVersion.RESNET50: 2048,
        ResNetVersion.RESNET101: 2048,
        ResNetVersion.RESNET152: 2048,
    }
    
    def __init__(
        self,
        resnet_version: ResNetVersion = ResNetVersion.RESNET50,
        pretrained: bool = True,
        output_dim: Optional[int] = None,
        freeze_layers: int = 0,
        use_multi_scale: bool = False,
        in_channels: int = 3,
        dropout_rate: float = 0.0,
    ):
        """
        初始化ResNet编码器
        
        参数:
            resnet_version: ResNet版本
            pretrained: 是否使用预训练权重
            output_dim: 可选的投影层输出维度（如果为None，则不添加投影层）
            freeze_layers: 要冻结的层数（从底层开始）
                          0 = 不冻结, -1 = 冻结全部
            use_multi_scale: 是否返回多尺度特征
            in_channels: 输入通道数（默认3用于RGB）
            dropout_rate: Dropout率
        """
        super().__init__()
        
        self.resnet_version = resnet_version
        self.pretrained = pretrained
        self.output_dim = output_dim
        self.freeze_layers = freeze_layers
        self.use_multi_scale = use_multi_scale
        self.in_channels = in_channels
        self.dropout_rate = dropout_rate
        
        self._base_feature_dim = self.RESNET_FEATURE_DIMS[resnet_version]
        
        self._build_model()
        self._apply_freeze_strategy()
        
    def _build_model(self):
        """构建ResNet模型"""
        resnet_getter = {
            ResNetVersion.RESNET18: models.resnet18,
            ResNetVersion.RESNET34: models.resnet34,
            ResNetVersion.RESNET50: models.resnet50,
            ResNetVersion.RESNET101: models.resnet101,
            ResNetVersion.RESNET152: models.resnet152,
        }
        
        weights = 'IMAGENET1K_V1' if self.pretrained else None
        resnet = resnet_getter[self.resnet_version](weights=weights)
        
        if self.in_channels != 3:
            original_conv1 = resnet.conv1
            resnet.conv1 = nn.Conv2d(
                self.in_channels,
                original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size,
                stride=original_conv1.stride,
                padding=original_conv1.padding,
                bias=original_conv1.bias is not None
            )
            if self.pretrained:
                nn.init.kaiming_normal_(resnet.conv1.weight, mode='fan_out', nonlinearity='relu')
        
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)
        else:
            self.dropout = nn.Identity()
        
        if self.output_dim is not None:
            self.projection = nn.Sequential(
                nn.Linear(self._base_feature_dim, self._base_feature_dim // 2),
                nn.BatchNorm1d(self._base_feature_dim // 2),
                nn.ReLU(),
                nn.Linear(self._base_feature_dim // 2, self.output_dim)
            )
        else:
            self.projection = nn.Identity()
        
    def _apply_freeze_strategy(self):
        """应用冻结策略"""
        all_layers = [
            ('conv1', self.conv1),
            ('bn1', self.bn1),
            ('layer1', self.layer1),
            ('layer2', self.layer2),
            ('layer3', self.layer3),
            ('layer4', self.layer4),
        ]
        
        if self.freeze_layers == -1:
            for name, layer in all_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        elif self.freeze_layers > 0:
            freeze_idx = min(self.freeze_layers, len(all_layers))
            for name, layer in all_layers[:freeze_idx]:
                for param in layer.parameters():
                    param.requires_grad = False
    
    def forward(
        self, 
        x: torch.Tensor,
        return_multi_scale: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入图像张量，形状为 (batch_size, channels, height, width)
            return_multi_scale: 是否返回多尺度特征
        
        返回:
            如果return_multi_scale=False: 特征向量，形状为 (batch_size, feature_dim)
            如果return_multi_scale=True: 多尺度特征字典
        """
        features = {}
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        features['conv1'] = x
        
        x = self.maxpool(x)
        
        x = self.layer1(x)
        features['layer1'] = x
        
        x = self.layer2(x)
        features['layer2'] = x
        
        x = self.layer3(x)
        features['layer3'] = x
        
        x = self.layer4(x)
        features['layer4'] = x
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        features['pooled'] = x
        
        x = self.dropout(x)
        x = self.projection(x)
        features['output'] = x
        
        if return_multi_scale or self.use_multi_scale:
            return features
        else:
            return x
    
    def get_feature_dim(self) -> int:
        """获取输出特征维度"""
        if self.output_dim is not None:
            return self.output_dim
        return self._base_feature_dim
    
    def freeze_all(self):
        """冻结所有层"""
        for param in self.parameters():
            param.requires_grad = False
    
    def unfreeze_all(self):
        """解冻所有层"""
        for param in self.parameters():
            param.requires_grad = True
    
    def unfreeze_from(self, layer_name: str):
        """从指定层开始解冻"""
        layer_names = ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4']
        if layer_name not in layer_names:
            raise ValueError(f"无效的层名: {layer_name}，可选: {layer_names}")
        
        start_idx = layer_names.index(layer_name)
        
        all_layers = [
            ('conv1', self.conv1),
            ('bn1', self.bn1),
            ('layer1', self.layer1),
            ('layer2', self.layer2),
            ('layer3', self.layer3),
            ('layer4', self.layer4),
        ]
        
        for i, (name, layer) in enumerate(all_layers):
            requires_grad = i >= start_idx
            for param in layer.parameters():
                param.requires_grad = requires_grad


def get_resnet_encoder(
    version: str = 'resnet50',
    pretrained: bool = True,
    output_dim: Optional[int] = None,
    freeze_layers: int = 0,
    **kwargs
) -> ResNetEncoder:
    """
    便捷函数，创建ResNet编码器
    
    参数:
        version: ResNet版本字符串 ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152')
        pretrained: 是否使用预训练权重
        output_dim: 输出特征维度
        freeze_layers: 冻结层数
        **kwargs: 其他参数传递给ResNetEncoder
    
    返回:
        ResNetEncoder实例
    """
    version_map = {
        'resnet18': ResNetVersion.RESNET18,
        'resnet34': ResNetVersion.RESNET34,
        'resnet50': ResNetVersion.RESNET50,
        'resnet101': ResNetVersion.RESNET101,
        'resnet152': ResNetVersion.RESNET152,
    }
    
    if version.lower() not in version_map:
        raise ValueError(f"不支持的ResNet版本: {version}")
    
    resnet_version = version_map[version.lower()]
    
    return ResNetEncoder(
        resnet_version=resnet_version,
        pretrained=pretrained,
        output_dim=output_dim,
        freeze_layers=freeze_layers,
        **kwargs
    )


class LightweightEncoder(nn.Module):
    """
    轻量级编码器，用于小数据集或快速原型
    
    不依赖预训练ResNet，从零开始训练
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        num_blocks: int = 4,
        output_dim: int = 512,
        dropout_rate: float = 0.1,
    ):
        """
        初始化轻量级编码器
        
        参数:
            in_channels: 输入通道数
            base_channels: 基础通道数
            num_blocks: 残差块数量
            output_dim: 输出特征维度
            dropout_rate: Dropout率
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.output_dim = output_dim
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.blocks = nn.ModuleList()
        current_channels = base_channels
        
        for i in range(num_blocks):
            out_channels = base_channels * (2 ** i)
            self.blocks.append(nn.Sequential(
                nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ))
            current_channels = out_channels
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(current_channels, output_dim),
            nn.BatchNorm1d(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.avgpool(x)
        x = self.head(x)
        
        return x
    
    def get_feature_dim(self) -> int:
        return self.output_dim
