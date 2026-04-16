import numpy as np
from typing import Tuple


def generate_synthetic_gait_data(
    n_subjects: int = 71,
    n_samples_per_subject: int = 10,
    tensor_size: Tuple[int, int, int] = (32, 22, 10),
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成合成的步态数据（模拟USF17Gal数据格式）
    
    真实数据: USF17Gal.mat 包含 731个32x22x10步态样本，71个类别
    
    参数:
        n_subjects: 类别数（人数）
        n_samples_per_subject: 每类样本数
        tensor_size: 张量尺寸 (height, width, frames)
        random_state: 随机种子
    
    返回:
        fea3D: 步态数据张量，形状为 (height, width, frames, n_samples)
        labels: 标签向量，形状为 (n_samples,)
    """
    np.random.seed(random_state)
    
    n_samples = n_subjects * n_samples_per_subject
    height, width, frames = tensor_size
    
    fea3D = np.zeros((height, width, frames, n_samples))
    labels = np.zeros(n_samples, dtype=np.int32)
    
    for subject_idx in range(n_subjects):
        base_gait = np.random.randn(height, width, frames) * 0.3 + 0.5
        
        for sample_idx in range(n_samples_per_subject):
            sample_idx_global = subject_idx * n_samples_per_subject + sample_idx
            
            noise = np.random.randn(height, width, frames) * 0.05
            gait_sample = np.clip(base_gait + noise, 0, 1)
            
            fea3D[:, :, :, sample_idx_global] = gait_sample
            labels[sample_idx_global] = subject_idx + 1
    
    return fea3D, labels


def test_3d_gait_recognition():
    """
    测试3D步态数据的MPCA和MPCALDA算法
    
    模拟MATLAB示例中的用法：
    load USF17Gal  % 32x22x10x731 的3D步态数据
    """
    print("=" * 60)
    print("测试1: 3D步态数据的MPCA算法")
    print("=" * 60)
    
    fea3D, labels = generate_synthetic_gait_data(
        n_subjects=71,
        n_samples_per_subject=10,
        tensor_size=(32, 22, 10)
    )
    
    print(f"数据形状: {fea3D.shape}")
    print(f"标签形状: {labels.shape}")
    print(f"类别数: {len(np.unique(labels))}")
    
    N = fea3D.ndim - 1
    Is = fea3D.shape
    numSpl = Is[3]
    
    print(f"\n张量阶数 N = {N}")
    print(f"样本数 = {numSpl}")
    
    from mpca import MPCA, MPCALDA
    
    testQ = 97
    variance_ratio = testQ / 100.0
    maxK = 1
    
    print(f"\n--- MPCA 参数 ---")
    print(f"方差保留率: {variance_ratio * 100}%")
    print(f"最大迭代次数: {maxK}")
    
    mpca = MPCA(
        variance_ratio=variance_ratio,
        max_iter=maxK
    )
    
    print("\n训练 MPCA 模型（无监督）...")
    mpca.fit(fea3D, labels=None)
    
    print(f"投影维度: {mpca.projected_dims_}")
    
    features = mpca.transform(fea3D, n_components=200)
    print(f"投影后特征形状: {features.shape}")
    
    weights = mpca.get_weights(n_components=200)
    print(f"权重向量形状: {weights.shape}")
    
    print("\n" + "=" * 60)
    print("测试2: 3D步态数据的MPCALDA算法")
    print("=" * 60)
    
    MPCADADim = 200
    
    print(f"\n--- MPCALDA 参数 ---")
    print(f"方差保留率: {variance_ratio * 100}%")
    print(f"LDA输入维度: {MPCADADim}")
    print(f"最大迭代次数: {maxK}")
    
    mpcalda = MPCALDA(
        mpca_variance_ratio=variance_ratio,
        mpca_dim_for_lda=MPCADADim,
        max_iter=maxK
    )
    
    print("\n训练 MPCALDA 模型...")
    mpcalda.fit(fea3D, labels=labels)
    
    print(f"MPCA投影维度: {mpcalda.mpca_projected_dims_}")
    print(f"LDA投影矩阵形状: {mpcalda.lda_projection_matrix_.shape}")
    
    lda_features = mpcalda.transform(fea3D)
    print(f"LDA投影后特征形状: {lda_features.shape}")
    
    print("\n" + "=" * 60)
    print("测试3: 序列级分类评估（模拟步态识别）")
    print("=" * 60)
    
    from mpca import MADAll
    
    np.random.seed(42)
    n_train = 500
    n_test = 210
    
    permutation = np.random.permutation(numSpl)
    train_idx = permutation[:n_train]
    test_idx = permutation[n_train:n_train + n_test]
    
    fea3D_train = fea3D[:, :, :, train_idx]
    labels_train = labels[train_idx]
    
    fea3D_test = fea3D[:, :, :, test_idx]
    labels_test = labels[test_idx]
    
    mpca_for_gait = MPCA(
        variance_ratio=variance_ratio,
        max_iter=maxK
    )
    mpca_for_gait.fit(fea3D_train, labels=labels_train)
    
    train_features = mpca_for_gait.transform(fea3D_train, n_components=300)
    test_features = mpca_for_gait.transform(fea3D_test, n_components=300)
    weights = mpca_for_gait.get_weights(n_components=300)
    
    print(f"训练特征形状: {train_features.shape}")
    print(f"测试特征形状: {test_features.shape}")
    
    print("\n--- 序列级匹配评估 ---")
    mad_classifier = MADAll()
    
    test_dims = [30, 60, 90, 120, 150, 200, 300]
    
    print("\n使用样本级最近邻（无序列匹配）:")
    rank1_sample, rank5_sample = mad_classifier.evaluate(
        train_features=train_features,
        train_labels=labels_train,
        test_features=test_features,
        test_labels=labels_test,
        test_dimensions=test_dims,
        weights=weights,
        use_sequence_matching=False
    )
    
    for dim, r1, r5 in zip(test_dims, rank1_sample, rank5_sample):
        print(f"  维度={dim:3d}: Rank-1={r1:.2%}, Rank-5={r5:.2%}")
    
    print("\n使用序列级对称匹配（步态识别常用）:")
    rank1_seq, rank5_seq = mad_classifier.evaluate(
        train_features=train_features,
        train_labels=labels_train,
        test_features=test_features,
        test_labels=labels_test,
        test_dimensions=test_dims,
        weights=weights,
        use_sequence_matching=True
    )
    
    for dim, r1, r5 in zip(test_dims, rank1_seq, rank5_seq):
        print(f"  维度={dim:3d}: Rank-1={r1:.2%}, Rank-5={r5:.2%}")
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)
    
    return {
        'mpca_model': mpca,
        'mpcalda_model': mpcalda,
        'classifier': mad_classifier
    }


if __name__ == '__main__':
    test_3d_gait_recognition()
