import numpy as np
from typing import Tuple


def generate_synthetic_face_data(
    n_subjects: int = 80,
    n_samples_per_subject: int = 4,
    image_size: Tuple[int, int] = (32, 32),
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成合成的人脸数据（模拟FERETC80A45数据格式）
    
    真实数据: FERETC80A45.mat 包含 320张32x32人脸图像，80个类别，每类4张
    
    参数:
        n_subjects: 类别数（人数）
        n_samples_per_subject: 每类样本数
        image_size: 图像尺寸 (height, width)
        random_state: 随机种子
    
    返回:
        fea2D: 图像数据张量，形状为 (height, width, n_samples)
        labels: 标签向量，形状为 (n_samples,)
    """
    np.random.seed(random_state)
    
    n_samples = n_subjects * n_samples_per_subject
    height, width = image_size
    
    fea2D = np.zeros((height, width, n_samples))
    labels = np.zeros(n_samples, dtype=np.int32)
    
    for subject_idx in range(n_subjects):
        base_face = np.random.randn(height, width) * 0.5 + 0.5
        
        for sample_idx in range(n_samples_per_subject):
            sample_idx_global = subject_idx * n_samples_per_subject + sample_idx
            
            noise = np.random.randn(height, width) * 0.1
            face_sample = np.clip(base_face + noise, 0, 1)
            
            fea2D[:, :, sample_idx_global] = face_sample
            labels[sample_idx_global] = subject_idx + 1
    
    return fea2D, labels


def test_2d_face_recognition():
    """
    测试2D人脸数据的MPCA和MPCALDA算法
    
    模拟MATLAB示例中的用法：
    load FERETC80A45  % 32x32x320 的2D人脸数据
    """
    print("=" * 60)
    print("测试1: 2D人脸数据的MPCA算法")
    print("=" * 60)
    
    fea2D, labels = generate_synthetic_face_data(
        n_subjects=80,
        n_samples_per_subject=4,
        image_size=(32, 32)
    )
    
    print(f"数据形状: {fea2D.shape}")
    print(f"标签形状: {labels.shape}")
    print(f"类别数: {len(np.unique(labels))}")
    
    N = fea2D.ndim - 1
    Is = fea2D.shape
    numSpl = Is[2]
    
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
    mpca.fit(fea2D, labels=None)
    
    print(f"投影维度: {mpca.projected_dims_}")
    
    features = mpca.transform(fea2D, n_components=100)
    print(f"投影后特征形状: {features.shape}")
    
    weights = mpca.get_weights(n_components=100)
    print(f"权重向量形状: {weights.shape}")
    
    print("\n--- 测试带标签的MPCA（监督特征排序）---")
    mpca_supervised = MPCA(
        variance_ratio=variance_ratio,
        max_iter=maxK
    )
    mpca_supervised.fit(fea2D, labels=labels)
    
    features_supervised = mpca_supervised.transform(fea2D, n_components=100)
    print(f"监督排序后特征形状: {features_supervised.shape}")
    
    print("\n" + "=" * 60)
    print("测试2: 2D人脸数据的MPCALDA算法")
    print("=" * 60)
    
    MPCADADim = 80
    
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
    mpcalda.fit(fea2D, labels=labels)
    
    print(f"MPCA投影维度: {mpcalda.mpca_projected_dims_}")
    print(f"LDA投影矩阵形状: {mpcalda.lda_projection_matrix_.shape}")
    
    lda_features = mpcalda.transform(fea2D)
    print(f"LDA投影后特征形状: {lda_features.shape}")
    
    mpca_features = mpcalda.transform_mpca(fea2D, n_components=100)
    print(f"仅MPCA投影特征形状: {mpca_features.shape}")
    
    lda_weights = mpcalda.get_lda_weights()
    print(f"LDA权重向量形状: {lda_weights.shape}")
    
    print("\n" + "=" * 60)
    print("测试3: 距离度量和分类")
    print("=" * 60)
    
    from mpca import MADAll, mad_distance
    
    np.random.seed(42)
    n_train = 240
    n_test = 80
    
    permutation = np.random.permutation(numSpl)
    train_idx = permutation[:n_train]
    test_idx = permutation[n_train:n_train + n_test]
    
    fea2D_train = fea2D[:, :, train_idx]
    labels_train = labels[train_idx]
    
    fea2D_test = fea2D[:, :, test_idx]
    labels_test = labels[test_idx]
    
    mpca_for_class = MPCA(
        variance_ratio=variance_ratio,
        max_iter=maxK
    )
    mpca_for_class.fit(fea2D_train, labels=labels_train)
    
    train_features = mpca_for_class.transform(fea2D_train, n_components=100)
    test_features = mpca_for_class.transform(fea2D_test, n_components=100)
    weights = mpca_for_class.get_weights(n_components=100)
    
    print(f"训练特征形状: {train_features.shape}")
    print(f"测试特征形状: {test_features.shape}")
    
    print("\n--- 计算MAD距离 ---")
    dist = mad_distance(train_features[0], test_features[0], weights)
    print(f"第一个训练样本和第一个测试样本的MAD距离: {dist:.4f}")
    
    print("\n--- 使用MADAll进行分类评估 ---")
    mad_classifier = MADAll()
    
    test_dims = [30, 60, 90, 100]
    rank1, rank5 = mad_classifier.evaluate(
        train_features=train_features,
        train_labels=labels_train,
        test_features=test_features,
        test_labels=labels_test,
        test_dimensions=test_dims,
        weights=weights,
        use_sequence_matching=False
    )
    
    print("\n不同维度的识别率:")
    for dim, r1, r5 in zip(test_dims, rank1, rank5):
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
    test_2d_face_recognition()
