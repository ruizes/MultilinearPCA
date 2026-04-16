import numpy as np
from typing import Tuple, List, Optional, Union


def mad_distance(
    features_a: np.ndarray, 
    features_b: np.ndarray, 
    weights: Optional[np.ndarray] = None
) -> float:
    """
    计算两个特征向量之间的MAD（Modified Angular Distance）距离
    
    MAD距离是一种改进的角距离，用于度量两个特征向量之间的相似度。
    
    参数:
        features_a: 第一个特征向量，形状为 (n_features,)
        features_b: 第二个特征向量，形状为 (n_features,)
        weights: 权重向量，形状为 (n_features,)，默认为None（所有权重为1）
    
    返回:
        MAD距离值，值越小表示越相似
    """
    if weights is None:
        weights = np.ones_like(features_a)
    
    weights = weights.flatten()
    if len(weights) < len(features_a):
        weights = weights[:len(weights)]
    else:
        weights = weights[:len(features_a)]
    
    weights = weights.reshape(1, -1)
    
    a = features_a.reshape(1, -1)
    b = features_b.reshape(1, -1)
    
    similarity = np.sum(a * b / weights)
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    
    distance = -similarity / (norm_a * norm_b)
    
    return distance


def mad_distance_matrix(
    train_features: np.ndarray, 
    test_features: np.ndarray, 
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    计算训练样本和测试样本之间的MAD距离矩阵
    
    参数:
        train_features: 训练特征矩阵，形状为 (n_train, n_features)
        test_features: 测试特征矩阵，形状为 (n_test, n_features)
        weights: 权重向量，形状为 (n_features,)
    
    返回:
        距离矩阵，形状为 (n_test, n_train)，其中 D[i,j] 是第i个测试样本
        与第j个训练样本之间的距离
    """
    n_train = train_features.shape[0]
    n_test = test_features.shape[0]
    n_features = train_features.shape[1]
    
    if weights is None:
        weights = np.ones(n_features)
    
    weights = weights.flatten()
    if len(weights) < n_features:
        weights = np.concatenate([weights, np.ones(n_features - len(weights))])
    else:
        weights = weights[:n_features]
    
    weights = weights.reshape(1, -1)
    
    distance_matrix = np.zeros((n_test, n_train))
    
    for i in range(n_test):
        test_sample = test_features[i, :].reshape(1, -1)
        for j in range(n_train):
            train_sample = train_features[j, :].reshape(1, -1)
            
            similarity = np.sum(train_sample * test_sample / weights)
            
            norm_train = np.linalg.norm(train_sample)
            norm_test = np.linalg.norm(test_sample)
            
            if norm_train < 1e-10 or norm_test < 1e-10:
                distance_matrix[i, j] = 0.0
            else:
                distance_matrix[i, j] = -similarity / (norm_train * norm_test)
    
    return distance_matrix


def euclidean_distance_matrix(
    train_features: np.ndarray, 
    test_features: np.ndarray
) -> np.ndarray:
    """
    计算欧氏距离矩阵（用于对比）
    
    参数:
        train_features: 训练特征矩阵
        test_features: 测试特征矩阵
    
    返回:
        距离矩阵
    """
    n_train = train_features.shape[0]
    n_test = test_features.shape[0]
    
    distance_matrix = np.zeros((n_test, n_train))
    
    for i in range(n_test):
        for j in range(n_train):
            distance_matrix[i, j] = np.linalg.norm(
                test_features[i, :] - train_features[j, :]
            )
    
    return distance_matrix


def nearest_neighbor_classifier(
    distance_matrix: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray
) -> Tuple[float, np.ndarray]:
    """
    最近邻分类器
    
    参数:
        distance_matrix: 距离矩阵，形状为 (n_test, n_train)
        train_labels: 训练标签，形状为 (n_train,)
        test_labels: 测试标签，形状为 (n_test,)
    
    返回:
        准确率和预测标签
    """
    n_test = distance_matrix.shape[0]
    
    nearest_indices = np.argmin(distance_matrix, axis=1)
    predictions = train_labels[nearest_indices]
    
    accuracy = np.mean(predictions == test_labels)
    
    return accuracy, predictions


def rank_k_accuracy(
    distance_matrix: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    k: int = 5
) -> float:
    """
    计算Rank-k准确率
    
    参数:
        distance_matrix: 距离矩阵
        train_labels: 训练标签
        test_labels: 测试标签
        k: 排名数
    
    返回:
        Rank-k准确率
    """
    n_test = distance_matrix.shape[0]
    correct = 0
    
    for i in range(n_test):
        sorted_indices = np.argsort(distance_matrix[i, :])
        top_k_labels = train_labels[sorted_indices[:k]]
        
        if test_labels[i] in top_k_labels:
            correct += 1
    
    return correct / n_test


class MADAll:
    """
    MAD距离度量和最近邻分类器（完整实现）
    
    实现了论文中的MAD（Modified Angular Distance）度量和对称匹配策略。
    支持序列级别的识别率计算（Rank-1和Rank-5）。
    
    参考论文中的Table II和Section IV.B, IV.C。
    """
    
    def __init__(self):
        pass
    
    def compute_distance_matrix(
        self,
        train_features: np.ndarray,
        test_features: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        计算MAD距离矩阵
        
        参数:
            train_features: 训练特征矩阵，形状为 (n_train, n_features)
            test_features: 测试特征矩阵，形状为 (n_test, n_features)
            weights: 权重向量，形状为 (n_features,)
        
        返回:
            距离矩阵，形状为 (n_test, n_train)
        """
        return mad_distance_matrix(train_features, test_features, weights)
    
    def sequence_matching(
        self,
        distance_matrix: np.ndarray,
        train_labels: np.ndarray,
        test_labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        序列级别的对称匹配
        
        实现了论文中的对称匹配策略：
        D_seq(i,j) = mean(min(D(i,j), axis=1)) + mean(min(D(i,j), axis=0))
        
        参数:
            distance_matrix: 样本级距离矩阵，形状为 (n_test_samples, n_train_samples)
            train_labels: 训练样本标签（同一序列的样本有相同标签）
            test_labels: 测试样本标签
        
        返回:
            序列级距离矩阵，形状为 (n_test_sequences, n_train_sequences)
            以及对应的序列标签映射
        """
        unique_train_seq = np.unique(train_labels)
        unique_test_seq = np.unique(test_labels)
        
        n_train_seq = len(unique_train_seq)
        n_test_seq = len(unique_test_seq)
        
        seq_distance_matrix = np.zeros((n_test_seq, n_train_seq))
        
        for i, test_seq_id in enumerate(unique_test_seq):
            test_sample_indices = np.where(test_labels == test_seq_id)[0]
            test_submatrix = distance_matrix[test_sample_indices, :]
            
            for j, train_seq_id in enumerate(unique_train_seq):
                train_sample_indices = np.where(train_labels == train_seq_id)[0]
                submatrix = test_submatrix[:, train_sample_indices]
                
                min_rows = np.min(submatrix, axis=1)
                min_cols = np.min(submatrix, axis=0)
                
                seq_distance_matrix[i, j] = np.mean(min_rows) + np.mean(min_cols)
        
        return seq_distance_matrix, unique_test_seq, unique_train_seq
    
    def evaluate(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        test_features: np.ndarray,
        test_labels: np.ndarray,
        test_dimensions: List[int],
        weights: Optional[np.ndarray] = None,
        use_sequence_matching: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        在不同特征维度上评估识别性能
        
        参数:
            train_features: 训练特征矩阵，形状为 (n_train, n_features)
            train_labels: 训练标签
            test_features: 测试特征矩阵，形状为 (n_test, n_features)
            test_labels: 测试标签
            test_dimensions: 要测试的特征维度列表（如 [30, 60, 90, ...]）
            weights: 权重向量，形状为 (n_features,)
            use_sequence_matching: 是否使用序列级匹配
        
        返回:
            rank_1_accuracies: 每个维度的Rank-1准确率
            rank_5_accuracies: 每个维度的Rank-5准确率
        """
        n_dims = len(test_dimensions)
        rank_1_accuracies = np.zeros(n_dims)
        rank_5_accuracies = np.zeros(n_dims)
        
        for i, dim in enumerate(test_dimensions):
            actual_dim = min(dim, train_features.shape[1])
            
            train_fea = train_features[:, :actual_dim]
            test_fea = test_features[:, :actual_dim]
            
            if weights is not None:
                w = weights[:actual_dim] if len(weights) >= actual_dim else weights
            else:
                w = None
            
            distance_matrix = self.compute_distance_matrix(train_fea, test_fea, w)
            
            if use_sequence_matching:
                seq_dist_matrix, unique_test_seq, unique_train_seq = self.sequence_matching(
                    distance_matrix, train_labels, test_labels
                )
                
                rank_1 = 0.0
                rank_5 = 0.0
                
                for s_idx in range(len(unique_test_seq)):
                    sorted_indices = np.argsort(seq_dist_matrix[s_idx, :])
                    top_1_label = unique_train_seq[sorted_indices[0]]
                    
                    if unique_test_seq[s_idx] == top_1_label:
                        rank_1 += 1.0
                    
                    top_5_labels = unique_train_seq[sorted_indices[:5]]
                    if unique_test_seq[s_idx] in top_5_labels:
                        rank_5 += 1.0
                
                rank_1_accuracies[i] = rank_1 / len(unique_test_seq)
                rank_5_accuracies[i] = rank_5 / len(unique_test_seq)
            else:
                rank_1_accuracies[i], _ = nearest_neighbor_classifier(
                    distance_matrix, train_labels, test_labels
                )
                rank_5_accuracies[i] = rank_k_accuracy(
                    distance_matrix, train_labels, test_labels, k=5
                )
        
        return rank_1_accuracies, rank_5_accuracies


def cosine_similarity(
    features_a: np.ndarray, 
    features_b: np.ndarray
) -> float:
    """
    计算余弦相似度
    
    参数:
        features_a: 第一个特征向量
        features_b: 第二个特征向量
    
    返回:
        余弦相似度值，范围 [-1, 1]
    """
    norm_a = np.linalg.norm(features_a)
    norm_b = np.linalg.norm(features_b)
    
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    
    return np.dot(features_a, features_b) / (norm_a * norm_b)
