import numpy as np
import torch
import torch.nn as nn
from typing import Optional, List, Tuple, Dict, Any, Union
from dataclasses import dataclass
import warnings

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    warnings.warn(
        "umap-learn 未安装。两阶段UMAP方法将不可用。"
        "请使用: pip install umap-learn"
    )


@dataclass
class UMAPConfig:
    """UMAP配置参数"""
    n_neighbors: int = 15
    n_components: int = 2
    metric: str = 'euclidean'
    learning_rate: float = 1.0
    min_dist: float = 0.1
    spread: float = 1.0
    set_op_mix_ratio: float = 1.0
    local_connectivity: float = 1.0
    repulsion_strength: float = 1.0
    negative_sample_rate: int = 5
    transform_queue_size: float = 4.0
    a: Optional[float] = None
    b: Optional[float] = None
    random_state: int = 42
    verbose: bool = False


class UMAPReducer:
    """
    UMAP降维器（两阶段方法）
    
    使用umap-learn库进行离线降维
    适用于:
    - 特征可视化
    - 离线数据预处理
    - 作为后处理步骤
    
    使用方法:
    1. 先用ResNet提取所有训练特征
    2. 用UMAPReducer.fit()拟合这些特征
    3. 用UMAPReducer.transform()降维新特征
    """
    
    def __init__(self, config: Optional[UMAPConfig] = None):
        """
        初始化UMAP降维器
        
        参数:
            config: UMAP配置参数
        """
        if not UMAP_AVAILABLE:
            raise ImportError(
                "umap-learn 未安装。请运行: pip install umap-learn"
            )
        
        self.config = config or UMAPConfig()
        self._umap_model: Optional[umap.UMAP] = None
        self._is_fitted = False
        
    def _create_umap_model(self) -> umap.UMAP:
        """创建UMAP模型实例"""
        return umap.UMAP(
            n_neighbors=self.config.n_neighbors,
            n_components=self.config.n_components,
            metric=self.config.metric,
            learning_rate=self.config.learning_rate,
            min_dist=self.config.min_dist,
            spread=self.config.spread,
            set_op_mix_ratio=self.config.set_op_mix_ratio,
            local_connectivity=self.config.local_connectivity,
            repulsion_strength=self.config.repulsion_strength,
            negative_sample_rate=self.config.negative_sample_rate,
            transform_queue_size=self.config.transform_queue_size,
            a=self.config.a,
            b=self.config.b,
            random_state=self.config.random_state,
            verbose=self.config.verbose,
        )
    
    def fit(
        self, 
        features: Union[np.ndarray, torch.Tensor],
        y: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> 'UMAPReducer':
        """
        拟合UMAP模型
        
        参数:
            features: 高维特征，形状为 (n_samples, n_features)
            y: 可选的标签，用于监督降维
        
        返回:
            self
        """
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        
        if y is not None and isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        
        self._umap_model = self._create_umap_model()
        self._umap_model.fit(features, y=y)
        self._is_fitted = True
        
        return self
    
    def transform(
        self, 
        features: Union[np.ndarray, torch.Tensor]
    ) -> np.ndarray:
        """
        降维新特征
        
        参数:
            features: 高维特征，形状为 (n_samples, n_features)
        
        返回:
            降维后的特征，形状为 (n_samples, n_components)
        """
        if not self._is_fitted:
            raise ValueError("模型尚未拟合，请先调用 fit() 方法")
        
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        
        return self._umap_model.transform(features)
    
    def fit_transform(
        self, 
        features: Union[np.ndarray, torch.Tensor],
        y: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> np.ndarray:
        """
        拟合并转换
        
        参数:
            features: 高维特征
            y: 可选标签
        
        返回:
            降维后的特征
        """
        self.fit(features, y)
        return self.transform(features)
    
    def get_embedding(self) -> Optional[np.ndarray]:
        """获取训练数据的嵌入"""
        if not self._is_fitted or self._umap_model is None:
            return None
        return self._umap_model.embedding_


class TwoPhaseUMAP:
    """
    两阶段ResNet-UMAP框架
    
    阶段1: 训练ResNet提取特征
    阶段2: 使用UMAP降维
    
    这种方法的优势:
    1. 稳定可靠（UMAP是成熟的算法）
    2. 计算效率高（分别优化）
    3. 适合可视化和探索性分析
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        umap_config: Optional[UMAPConfig] = None,
        device: Optional[torch.device] = None
    ):
        """
        初始化两阶段框架
        
        参数:
            encoder: 特征编码器（如ResNetEncoder）
            umap_config: UMAP配置
            device: 计算设备
        """
        self.encoder = encoder
        self.umap_reducer = UMAPReducer(umap_config)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.encoder.to(self.device)
        self._umap_fitted = False
        
    def extract_features(
        self,
        dataloader: torch.utils.data.DataLoader,
        return_labels: bool = False,
        verbose: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        从数据加载器提取特征
        
        参数:
            dataloader: PyTorch DataLoader
            return_labels: 是否返回标签
            verbose: 是否显示进度
        
        返回:
            特征数组，或 (特征数组, 标签数组)
        """
        self.encoder.eval()
        
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 2:
                        x, y = batch
                        x = x.to(self.device)
                        features = self.encoder(x)
                        all_features.append(features.cpu().numpy())
                        all_labels.append(y.cpu().numpy())
                    else:
                        x = batch[0].to(self.device)
                        features = self.encoder(x)
                        all_features.append(features.cpu().numpy())
                else:
                    x = batch.to(self.device)
                    features = self.encoder(x)
                    all_features.append(features.cpu().numpy())
        
        features = np.concatenate(all_features, axis=0)
        
        if return_labels and all_labels:
            labels = np.concatenate(all_labels, axis=0)
            return features, labels
        
        return features
    
    def fit_umap(
        self,
        features: Union[np.ndarray, torch.Tensor],
        labels: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> 'TwoPhaseUMAP':
        """
        拟合UMAP模型
        
        参数:
            features: 高维特征
            labels: 可选标签（用于监督降维）
        
        返回:
            self
        """
        self.umap_reducer.fit(features, y=labels)
        self._umap_fitted = True
        return self
    
    def transform(
        self,
        x: Union[torch.Tensor, np.ndarray, torch.utils.data.DataLoader]
    ) -> np.ndarray:
        """
        端到端转换：编码 + UMAP降维
        
        参数:
            x: 可以是:
               - torch.Tensor: 批次图像
               - np.ndarray: 批次特征（跳过编码）
               - DataLoader: 数据加载器
        
        返回:
            降维后的特征
        """
        if isinstance(x, torch.utils.data.DataLoader):
            features = self.extract_features(x, return_labels=False)
        elif isinstance(x, torch.Tensor):
            self.encoder.eval()
            with torch.no_grad():
                x = x.to(self.device)
                features = self.encoder(x).cpu().numpy()
        else:
            features = x
        
        if not self._umap_fitted:
            raise ValueError("UMAP模型尚未拟合，请先调用 fit_umap()")
        
        return self.umap_reducer.transform(features)
    
    def fit_transform_with_dataloader(
        self,
        train_loader: torch.utils.data.DataLoader,
        test_loader: Optional[torch.utils.data.DataLoader] = None,
        use_labels: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        使用DataLoader进行完整的两阶段处理
        
        参数:
            train_loader: 训练数据加载器
            test_loader: 可选的测试数据加载器
            use_labels: 是否使用标签进行监督降维
        
        返回:
            如果提供了test_loader: (train_embedding, test_embedding)
            否则: train_embedding
        """
        if use_labels:
            train_features, train_labels = self.extract_features(
                train_loader, return_labels=True
            )
            self.fit_umap(train_features, labels=train_labels)
        else:
            train_features = self.extract_features(train_loader, return_labels=False)
            self.fit_umap(train_features)
        
        train_embedding = self.umap_reducer.get_embedding()
        if train_embedding is None:
            train_embedding = self.umap_reducer.transform(train_features)
        
        if test_loader is not None:
            test_features = self.extract_features(test_loader, return_labels=False)
            test_embedding = self.umap_reducer.transform(test_features)
            return train_embedding, test_embedding
        
        return train_embedding


class IncrementalUMAP:
    """
    增量式UMAP，用于流式数据或大规模数据
    
    适用于数据量太大无法一次性处理的情况
    """
    
    def __init__(
        self,
        n_components: int = 2,
        n_neighbors: int = 15,
        batch_size: int = 1000,
        random_state: int = 42
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.random_state = random_state
        
        self._reference_data: Optional[np.ndarray] = None
        self._umap_model: Optional[umap.UMAP] = None
        
    def fit_reference(
        self, 
        data: np.ndarray,
        y: Optional[np.ndarray] = None
    ) -> 'IncrementalUMAP':
        """
        使用参考数据拟合UMAP模型
        
        参数:
            data: 参考数据（代表性子集）
            y: 可选标签
        """
        if not UMAP_AVAILABLE:
            raise ImportError("umap-learn 未安装")
        
        self._reference_data = data.copy()
        
        self._umap_model = umap.UMAP(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            random_state=self.random_state,
            transform_mode='embedding'
        )
        
        self._umap_model.fit(data, y=y)
        
        return self
    
    def transform_new(
        self,
        new_data: np.ndarray,
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        增量转换新数据
        
        参数:
            new_data: 新数据
            batch_size: 批次大小
        
        返回:
            降维后的特征
        """
        if self._umap_model is None:
            raise ValueError("参考模型尚未拟合")
        
        batch_size = batch_size or self.batch_size
        
        n_samples = new_data.shape[0]
        embeddings = []
        
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch = new_data[start:end]
            embedding = self._umap_model.transform(batch)
            embeddings.append(embedding)
        
        return np.concatenate(embeddings, axis=0)


def visualize_embedding(
    embedding: np.ndarray,
    labels: Optional[np.ndarray] = None,
    title: str = "UMAP Embedding",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    可视化UMAP嵌入
    
    参数:
        embedding: 降维后的特征，形状为 (n_samples, 2) 或 (n_samples, 3)
        labels: 可选标签，用于着色
        title: 图表标题
        save_path: 可选保存路径
        show: 是否显示图表
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib 未安装，请运行: pip install matplotlib")
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if embedding.shape[1] == 2:
        if labels is not None:
            scatter = ax.scatter(
                embedding[:, 0], embedding[:, 1],
                c=labels, cmap='tab10', alpha=0.6, s=20
            )
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(embedding[:, 0], embedding[:, 1], alpha=0.6, s=20)
        
        ax.set_xlabel('UMAP Dimension 1')
        ax.set_ylabel('UMAP Dimension 2')
        
    elif embedding.shape[1] == 3:
        from mpl_toolkits.mplot3d import Axes3D
        ax = fig.add_subplot(111, projection='3d')
        
        if labels is not None:
            scatter = ax.scatter(
                embedding[:, 0], embedding[:, 1], embedding[:, 2],
                c=labels, cmap='tab10', alpha=0.6, s=20
            )
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(
                embedding[:, 0], embedding[:, 1], embedding[:, 2],
                alpha=0.6, s=20
            )
        
        ax.set_xlabel('UMAP Dimension 1')
        ax.set_ylabel('UMAP Dimension 2')
        ax.set_zlabel('UMAP Dimension 3')
        
    else:
        raise ValueError("只支持2D或3D嵌入可视化")
    
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return fig, ax
