import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigs
from typing import Tuple, List, Optional, Union
from .tensor_utils import tenmat, ttm, tensor_mtimes_except


class MPCA:
    """
    多线性主成分分析 (Multilinear Principal Component Analysis)
    
    实现了论文中的MPCA算法：
    Haiping Lu, K.N. Plataniotis, and A.N. Venetsanopoulos,
    "MPCA: Multilinear Principal Component Analysis of Tensor Objects",
    IEEE Transactions on Neural Networks, Vol. 19, No. 1, Page: 18-39, January 2008.
    
    支持N=2,3,4阶张量数据。
    
    属性:
        projection_matrices_: 投影矩阵列表（每个模式一个）
        mean_: 训练数据的均值张量
        sorted_indices_: 特征排序索引（按方差或判别力降序）
        weights_: 权重张量（用于改进距离度量）
        eigenvalues_: 各模式的特征值列表
        projected_dims_: 各模式的降维维度
    """
    
    def __init__(
        self,
        variance_ratio: float = 0.97,
        max_iter: int = 1,
        random_state: Optional[int] = None
    ):
        """
        初始化MPCA模型
        
        参数:
            variance_ratio: 每个模式保留的方差比例（如0.97表示保留97%）
                           对应MATLAB中的testQ参数（如97）
            max_iter: 最大迭代次数，建议值为1
                     对应MATLAB中的maxK参数
            random_state: 随机种子（用于可复现性）
        """
        self.variance_ratio = variance_ratio
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.projection_matrices_: List[np.ndarray] = []
        self.mean_: Optional[np.ndarray] = None
        self.sorted_indices_: Optional[np.ndarray] = None
        self.weights_: Optional[np.ndarray] = None
        self.eigenvalues_: List[np.ndarray] = []
        self.projected_dims_: List[int] = []
        self._tensor_order: int = 0
        
    def _check_supported_order(self, order: int) -> None:
        """检查是否支持指定阶数的张量"""
        if order not in [2, 3, 4]:
            raise ValueError(
                f"只支持2, 3, 4阶张量样本，当前为{order}阶。"
                f"如需支持更高阶，请修改代码或联系开发者。"
            )
    
    def _get_sample_tensor(
        self, 
        TX: np.ndarray, 
        sample_idx: int, 
        order: int
    ) -> np.ndarray:
        """获取指定索引的样本张量"""
        if order == 2:
            return TX[:, :, sample_idx]
        elif order == 3:
            return TX[:, :, :, sample_idx]
        elif order == 4:
            return TX[:, :, :, :, sample_idx]
        else:
            raise ValueError(f"不支持的张量阶数: {order}")
    
    def fit(
        self, 
        TX: np.ndarray, 
        labels: Optional[np.ndarray] = None
    ) -> 'MPCA':
        """
        训练MPCA模型
        
        参数:
            TX: 训练数据张量，最后一维是样本维度。
                例如：对于2D图像（32x32），100个样本，形状为 (32, 32, 100)
                对于3D步态数据（32x22x10），731个样本，形状为 (32, 22, 10, 731)
            labels: 样本类别标签，形状为 (n_samples,)。
                   如果为None或全为-1，则进行无监督学习（按方差排序）。
                   对应MATLAB中的gndTX参数。
        
        返回:
            self: 训练后的模型
        """
        full_shape = TX.shape
        n_samples = full_shape[-1]
        N = len(full_shape) - 1
        
        self._tensor_order = N
        self._check_supported_order(N)
        
        sample_dims = list(full_shape[:N])
        
        if labels is None:
            labels = np.full(n_samples, -1)
        else:
            labels = np.asarray(labels).flatten()
        
        TX_mean = np.mean(TX, axis=N, keepdims=True)
        self.mean_ = TX_mean.squeeze()
        
        TX_centered = TX - np.tile(TX_mean, [1] * N + [n_samples])
        
        projection_matrices = []
        projection_matrices_T = []
        eigenvalues = []
        
        for n in range(N):
            In = sample_dims[n]
            Phi = np.zeros((In, In), dtype=np.float64)
            
            for m in range(n_samples):
                Xm = self._get_sample_tensor(TX_centered, m, N)
                Xn = tenmat(Xm, n)
                Phi += Xn @ Xn.T
            
            eigvals, eigvecs = eigh(Phi)
            
            sorted_indices = np.argsort(eigvals)[::-1]
            eigvals_sorted = eigvals[sorted_indices]
            eigvecs_sorted = eigvecs[:, sorted_indices]
            
            projection_matrices.append(eigvecs_sorted)
            projection_matrices_T.append(eigvecs_sorted.T)
            eigenvalues.append(eigvals_sorted)
        
        cumulative_vars = []
        for n in range(N):
            eigvals_n = eigenvalues[n]
            total_var = np.sum(eigvals_n)
            cumulative = np.cumsum(eigvals_n) / total_var
            cumulative_vars.append(cumulative)
        
        if self.max_iter > 0:
            projected_dims = []
            reduced_projections_T = []
            
            for n in range(N):
                cum = cumulative_vars[n]
                idxs = np.where(cum >= self.variance_ratio)[0]
                if len(idxs) == 0:
                    Pn = len(cum)
                else:
                    Pn = idxs[0] + 1
                
                projected_dims.append(Pn)
                reduced_projections_T.append(projection_matrices_T[n][:Pn, :])
            
            for iter_k in range(self.max_iter):
                new_projections = []
                new_projections_T = []
                new_eigenvalues = []
                
                for n in range(N):
                    In = sample_dims[n]
                    Pn = projected_dims[n]
                    Phi = np.zeros((In, In), dtype=np.float64)
                    
                    other_modes = [i for i in range(N) if i != n]
                    other_projections = [reduced_projections_T[i] for i in other_modes]
                    
                    for m in range(n_samples):
                        Xm = self._get_sample_tensor(TX_centered, m, N)
                        
                        result = Xm.copy()
                        for proj, mode in zip(other_projections, other_modes):
                            result = ttm(result, proj, mode)
                        
                        Xn = tenmat(result, n)
                        Phi += Xn @ Xn.T
                    
                    if Pn < In:
                        try:
                            eigvals_k, eigvecs_k = eigs(Phi, k=Pn, which='LM')
                            eigvals_k = np.real(eigvals_k)
                            eigvecs_k = np.real(eigvecs_k)
                            
                            sorted_idx = np.argsort(eigvals_k)[::-1]
                            eigvals_k = eigvals_k[sorted_idx]
                            eigvecs_k = eigvecs_k[:, sorted_idx]
                        except:
                            eigvals_k, eigvecs_k = eigh(Phi)
                            sorted_idx = np.argsort(eigvals_k)[::-1]
                            eigvals_k = eigvals_k[sorted_idx[:Pn]]
                            eigvecs_k = eigvecs_k[:, sorted_idx[:Pn]]
                    else:
                        eigvals_k, eigvecs_k = eigh(Phi)
                        sorted_idx = np.argsort(eigvals_k)[::-1]
                        eigvals_k = eigvals_k[sorted_idx[:Pn]]
                        eigvecs_k = eigvecs_k[:, sorted_idx[:Pn]]
                    
                    new_projections.append(eigvecs_k)
                    new_projections_T.append(eigvecs_k.T)
                    new_eigenvalues.append(eigvals_k)
                
                reduced_projections_T = new_projections_T
            
            self.projection_matrices_ = new_projections
            self.projected_dims_ = projected_dims
            self.eigenvalues_ = new_eigenvalues
        else:
            if self.variance_ratio < 1.0:
                raise ValueError("当 max_iter=0 时，variance_ratio 必须为 1.0")
            
            self.projection_matrices_ = projection_matrices
            self.projected_dims_ = sample_dims
            self.eigenvalues_ = eigenvalues
        
        self._compute_weights()
        self._compute_sorted_indices(TX_centered, labels)
        
        return self
    
    def _compute_weights(self) -> None:
        """计算权重张量"""
        N = self._tensor_order
        projected_dims = self.projected_dims_
        eigenvalues = self.eigenvalues_
        
        if N == 2:
            weights = np.zeros((projected_dims[0], projected_dims[1]))
            for i1 in range(projected_dims[0]):
                for i2 in range(projected_dims[1]):
                    weights[i1, i2] = np.sqrt(
                        eigenvalues[0][i1] * eigenvalues[1][i2]
                    )
        elif N == 3:
            weights = np.zeros((projected_dims[0], projected_dims[1], projected_dims[2]))
            for i1 in range(projected_dims[0]):
                for i2 in range(projected_dims[1]):
                    for i3 in range(projected_dims[2]):
                        weights[i1, i2, i3] = np.sqrt(
                            eigenvalues[0][i1] * eigenvalues[1][i2] * eigenvalues[2][i3]
                        )
        elif N == 4:
            weights = np.zeros((
                projected_dims[0], projected_dims[1], 
                projected_dims[2], projected_dims[3]
            ))
            for i1 in range(projected_dims[0]):
                for i2 in range(projected_dims[1]):
                    for i3 in range(projected_dims[2]):
                        for i4 in range(projected_dims[3]):
                            weights[i1, i2, i3, i4] = np.sqrt(
                                eigenvalues[0][i1] * eigenvalues[1][i2] * 
                                eigenvalues[2][i3] * eigenvalues[3][i4]
                            )
        else:
            raise ValueError(f"不支持的张量阶数: {N}")
        
        self.weights_ = weights
    
    def _compute_sorted_indices(
        self, 
        TX_centered: np.ndarray, 
        labels: np.ndarray
    ) -> None:
        """计算特征排序索引"""
        N = self._tensor_order
        n_samples = TX_centered.shape[-1]
        projected_dims = self.projected_dims_
        
        projected = TX_centered.copy()
        for i in range(N):
            projected = ttm(projected, self.projection_matrices_[i].T, i)
        
        vec_dim = int(np.prod(projected_dims))
        vec_projected = projected.reshape(vec_dim, n_samples)
        
        if np.max(labels) < 0:
            variances = np.sum(vec_projected ** 2, axis=1)
            sorted_indices = np.argsort(variances)[::-1]
        else:
            unique_labels = np.unique(labels)
            n_classes = len(unique_labels)
            
            class_indices = []
            class_sizes = []
            for label in unique_labels:
                idxs = np.where(labels == label)[0]
                class_indices.append(idxs)
                class_sizes.append(len(idxs))
            
            global_mean = np.mean(vec_projected, axis=1, keepdims=True)
            
            within_class = np.zeros(vec_dim)
            between_class = np.zeros(vec_dim)
            
            for i in range(n_classes):
                cls_data = vec_projected[:, class_indices[i]]
                cls_mean = np.mean(cls_data, axis=1, keepdims=True)
                
                diff = cls_data - cls_mean
                within_class += np.sum(diff ** 2, axis=1)
                
                mean_diff = cls_mean - global_mean
                between_class += class_sizes[i] * (mean_diff.flatten() ** 2)
            
            fisher_ratio = between_class / (within_class + 1e-10)
            sorted_indices = np.argsort(fisher_ratio)[::-1]
        
        self.sorted_indices_ = sorted_indices
    
    def transform(
        self, 
        TX: np.ndarray, 
        n_components: Optional[int] = None
    ) -> np.ndarray:
        """
        对数据进行MPCA投影
        
        参数:
            TX: 输入数据张量，形状与训练时相同
            n_components: 可选，指定返回的特征维度（从排序后的特征中选择前n个）
                         如果为None，则返回所有特征
        
        返回:
            投影后的特征矩阵，形状为 (n_samples, n_features)
            其中 n_features 为 n_components 或所有投影维度的乘积
        """
        if self.mean_ is None:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        
        N = self._tensor_order
        full_shape = TX.shape
        n_samples = full_shape[-1]
        
        mean_expanded = np.expand_dims(self.mean_, axis=N)
        TX_centered = TX - np.tile(mean_expanded, [1] * N + [n_samples])
        
        projected = TX_centered.copy()
        for i in range(N):
            projected = ttm(projected, self.projection_matrices_[i].T, i)
        
        vec_dim = int(np.prod(self.projected_dims_))
        vec_projected = projected.reshape(vec_dim, n_samples).T
        
        if n_components is not None:
            if n_components > len(self.sorted_indices_):
                n_components = len(self.sorted_indices_)
            selected_indices = self.sorted_indices_[:n_components]
            return vec_projected[:, selected_indices]
        
        return vec_projected[:, self.sorted_indices_]
    
    def fit_transform(
        self, 
        TX: np.ndarray, 
        labels: Optional[np.ndarray] = None,
        n_components: Optional[int] = None
    ) -> np.ndarray:
        """
        训练模型并对训练数据进行投影
        
        参数:
            TX: 训练数据张量
            labels: 样本类别标签
            n_components: 可选，返回的特征维度
        
        返回:
            投影后的特征矩阵
        """
        self.fit(TX, labels)
        return self.transform(TX, n_components)
    
    def get_weights(
        self, 
        n_components: Optional[int] = None
    ) -> np.ndarray:
        """
        获取向量化后的权重
        
        参数:
            n_components: 可选，指定特征维度
        
        返回:
            权重向量，形状为 (n_features,)
        """
        if self.weights_ is None:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        
        vec_weights = self.weights_.flatten()
        vec_weights = vec_weights[self.sorted_indices_]
        
        if n_components is not None:
            if n_components > len(vec_weights):
                n_components = len(vec_weights)
            return vec_weights[:n_components]
        
        return vec_weights
