import numpy as np
from scipy.linalg import eigh, inv
from scipy.sparse.linalg import eigs
from typing import Tuple, List, Optional, Union
from .tensor_utils import tenmat, ttm


class MPCALDA:
    """
    多线性主成分分析 + 线性判别分析 (MPCA+LDA)
    
    实现了论文中的MPCA+LDA算法：
    Haiping Lu, K.N. Plataniotis, and A.N. Venetsanopoulos,
    "MPCA: Multilinear Principal Component Analysis of Tensor Objects",
    IEEE Transactions on Neural Networks, Vol. 19, No. 1, Page: 18-39, January 2008.
    
    该算法在MPCA降维的基础上，进一步应用LDA进行监督降维，
    使得特征更适合分类任务。
    
    属性:
        mpca_projection_matrices_: MPCA阶段的投影矩阵列表
        lda_projection_matrix_: LDA阶段的投影矩阵
        mean_: 训练数据的均值张量
        sorted_indices_: MPCA特征排序索引（按Fisher判别力降序）
        lda_weights_: LDA权重向量
        mpca_eigenvalues_: MPCA各模式的特征值列表
        mpca_projected_dims_: MPCA各模式的降维维度
        mpca_dim_for_lda_: 输入LDA的MPCA特征维度
    """
    
    def __init__(
        self,
        mpca_variance_ratio: float = 0.97,
        mpca_dim_for_lda: int = 200,
        max_iter: int = 1,
        random_state: Optional[int] = None
    ):
        """
        初始化MPCALDA模型
        
        参数:
            mpca_variance_ratio: MPCA阶段每个模式保留的方差比例（如0.97表示保留97%）
                                对应MATLAB中的testQ参数
            mpca_dim_for_lda: 输入LDA的MPCA特征维度
                             对应MATLAB中的MPCADADim参数
                             该参数对识别性能有显著影响，建议测试不同值
            max_iter: MPCA阶段的最大迭代次数，建议值为1
                     对应MATLAB中的maxK参数
            random_state: 随机种子（用于可复现性）
        """
        self.mpca_variance_ratio = mpca_variance_ratio
        self.mpca_dim_for_lda = mpca_dim_for_lda
        self.max_iter = max_iter
        self.random_state = random_state
        
        self.mpca_projection_matrices_: List[np.ndarray] = []
        self.lda_projection_matrix_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.sorted_indices_: Optional[np.ndarray] = None
        self.lda_weights_: Optional[np.ndarray] = None
        self.mpca_eigenvalues_: List[np.ndarray] = []
        self.mpca_projected_dims_: List[int] = []
        self.mpca_dim_for_lda_: int = 0
        self._tensor_order: int = 0
        self._n_classes: int = 0
        
    def _check_supported_order(self, order: int) -> None:
        """检查是否支持指定阶数的张量"""
        if order not in [2, 3, 4]:
            raise ValueError(
                f"只支持2, 3, 4阶张量样本，当前为{order}阶。"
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
        labels: np.ndarray
    ) -> 'MPCALDA':
        """
        训练MPCALDA模型
        
        参数:
            TX: 训练数据张量，最后一维是样本维度。
                例如：对于2D图像（32x32），100个样本，形状为 (32, 32, 100)
                对于3D步态数据（32x22x10），731个样本，形状为 (32, 22, 10, 731)
            labels: 样本类别标签，形状为 (n_samples,)。
                   必须提供类别标签，因为LDA是监督学习方法。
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
        
        labels = np.asarray(labels).flatten()
        unique_labels = np.unique(labels)
        n_classes = len(unique_labels)
        self._n_classes = n_classes
        
        if n_classes < 2:
            raise ValueError("LDA需要至少2个类别")
        
        class_indices = []
        class_sizes = []
        for label in unique_labels:
            idxs = np.where(labels == label)[0]
            class_indices.append(idxs)
            class_sizes.append(len(idxs))
        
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
                idxs = np.where(cum >= self.mpca_variance_ratio)[0]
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
            
            self.mpca_projection_matrices_ = new_projections
            self.mpca_projected_dims_ = projected_dims
            self.mpca_eigenvalues_ = new_eigenvalues
        else:
            if self.mpca_variance_ratio < 1.0:
                raise ValueError("当 max_iter=0 时，mpca_variance_ratio 必须为 1.0")
            
            self.mpca_projection_matrices_ = projection_matrices
            self.mpca_projected_dims_ = sample_dims
            self.mpca_eigenvalues_ = eigenvalues
        
        projected = TX_centered.copy()
        for i in range(N):
            projected = ttm(projected, self.mpca_projection_matrices_[i].T, i)
        
        vec_dim = int(np.prod(self.mpca_projected_dims_))
        vec_projected = projected.reshape(vec_dim, n_samples)
        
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
        
        mpca_dim_for_lda = min(self.mpca_dim_for_lda, len(sorted_indices))
        self.mpca_dim_for_lda_ = mpca_dim_for_lda
        
        selected_indices = sorted_indices[:mpca_dim_for_lda]
        vec_projected_selected = vec_projected[selected_indices, :]
        
        SB = np.zeros((mpca_dim_for_lda, mpca_dim_for_lda))
        global_mean_selected = np.mean(vec_projected_selected, axis=1, keepdims=True)
        
        for i in range(n_classes):
            cls_data = vec_projected_selected[:, class_indices[i]]
            cls_mean = np.mean(cls_data, axis=1, keepdims=True) - global_mean_selected
            SB += class_sizes[i] * (cls_mean @ cls_mean.T)
        
        total_scatter = vec_projected_selected @ vec_projected_selected.T
        SW = total_scatter - SB
        
        lda_dim = min(n_classes - 1, mpca_dim_for_lda)
        
        if lda_dim < 1:
            raise ValueError("LDA维度必须至少为1")
        
        if np.linalg.matrix_rank(SW) < mpca_dim_for_lda:
            SW = SW + 1e-6 * np.eye(mpca_dim_for_lda)
        
        try:
            SW_inv = inv(SW)
            eigvals_lda, eigvecs_lda = eigs(SW_inv @ SB, k=lda_dim, which='LM')
            eigvals_lda = np.real(eigvals_lda)
            eigvecs_lda = np.real(eigvecs_lda)
            
            sorted_idx_lda = np.argsort(eigvals_lda)[::-1]
            eigvals_lda = eigvals_lda[sorted_idx_lda]
            eigvecs_lda = eigvecs_lda[:, sorted_idx_lda]
        except:
            eigvals_lda, eigvecs_lda = eigh(SW_inv @ SB)
            sorted_idx_lda = np.argsort(eigvals_lda)[::-1]
            eigvals_lda = eigvals_lda[sorted_idx_lda[:lda_dim]]
            eigvecs_lda = eigvecs_lda[:, sorted_idx_lda[:lda_dim]]
        
        self.lda_projection_matrix_ = eigvecs_lda
        self.lda_weights_ = np.sqrt(np.maximum(eigvals_lda, 0))
        
        return self
    
    def transform(
        self, 
        TX: np.ndarray, 
        n_components: Optional[int] = None
    ) -> np.ndarray:
        """
        对数据进行MPCALDA投影
        
        参数:
            TX: 输入数据张量，形状与训练时相同
            n_components: 可选，指定返回的LDA特征维度
                         如果为None，则返回所有LDA特征（最多n_classes-1维）
        
        返回:
            投影后的特征矩阵，形状为 (n_samples, n_features)
            其中 n_features 为 n_components 或 n_classes-1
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
            projected = ttm(projected, self.mpca_projection_matrices_[i].T, i)
        
        vec_dim = int(np.prod(self.mpca_projected_dims_))
        vec_projected = projected.reshape(vec_dim, n_samples).T
        
        selected_indices = self.sorted_indices_[:self.mpca_dim_for_lda_]
        mpca_features = vec_projected[:, selected_indices]
        
        lda_features = mpca_features @ self.lda_projection_matrix_
        
        if n_components is not None:
            if n_components > lda_features.shape[1]:
                n_components = lda_features.shape[1]
            return lda_features[:, :n_components]
        
        return lda_features
    
    def transform_mpca(
        self, 
        TX: np.ndarray, 
        n_components: Optional[int] = None
    ) -> np.ndarray:
        """
        只进行MPCA投影（不进行LDA投影）
        
        参数:
            TX: 输入数据张量
            n_components: 可选，指定返回的MPCA特征维度
        
        返回:
            MPCA投影后的特征矩阵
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
            projected = ttm(projected, self.mpca_projection_matrices_[i].T, i)
        
        vec_dim = int(np.prod(self.mpca_projected_dims_))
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
        labels: np.ndarray,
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
    
    def get_lda_weights(self) -> np.ndarray:
        """
        获取LDA权重向量
        
        返回:
            LDA权重向量，形状为 (n_lda_features,)
        """
        if self.lda_weights_ is None:
            raise ValueError("模型尚未训练，请先调用 fit() 方法")
        return self.lda_weights_
