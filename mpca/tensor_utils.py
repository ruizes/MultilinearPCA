import numpy as np
from typing import List, Tuple, Optional, Union


def tenmat(tensor: np.ndarray, mode: int) -> np.ndarray:
    """
    张量在指定模式上展开为矩阵（MATLAB tenmat 等价实现）
    
    参数:
        tensor: 输入张量，形状为 (I1, I2, ..., IN)
        mode: 展开模式，从0开始（与MATLAB的1开始不同）
    
    返回:
        展开后的矩阵，形状为 (Imode, I1*I2*...*I(mode-1)*I(mode+1)*...*IN)
    
    示例:
        对于3D张量 (32, 22, 10):
        - mode=0 展开为 (32, 22*10) = (32, 220)
        - mode=1 展开为 (22, 32*10) = (22, 320)
        - mode=2 展开为 (10, 32*22) = (10, 704)
    """
    ndim = tensor.ndim
    if mode < 0 or mode >= ndim:
        raise ValueError(f"Mode {mode} 超出范围 [0, {ndim-1}]")
    
    perm = [mode] + [i for i in range(ndim) if i != mode]
    permuted = np.transpose(tensor, axes=perm)
    
    mode_size = tensor.shape[mode]
    other_size = int(np.prod([tensor.shape[i] for i in range(ndim) if i != mode]))
    
    return permuted.reshape(mode_size, other_size)


def get_product_index(ndim: int, exclude_mode: int) -> List[int]:
    """
    获取除指定模式外的所有模式索引列表
    
    参数:
        ndim: 张量的维度数
        exclude_mode: 要排除的模式
    
    返回:
        模式索引列表
    """
    return [i for i in range(ndim) if i != exclude_mode]


def ttm(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """
    张量-矩阵乘法（Tensor-Times-Matrix，MATLAB ttm 等价实现）
    
    在指定模式上用矩阵乘以张量
    
    参数:
        tensor: 输入张量，形状为 (I1, I2, ..., IN)
        matrix: 投影矩阵，形状为 (J, Imode)
        mode: 要相乘的模式
    
    返回:
        结果张量，形状为 (I1, ..., J, ..., IN)（第mode维变为J）
    
    示例:
        tensor (32, 22, 10), matrix (10, 32), mode=0
        -> 结果 (10, 22, 10)
    """
    ndim = tensor.ndim
    if mode < 0 or mode >= ndim:
        raise ValueError(f"Mode {mode} 超出范围 [0, {ndim-1}]")
    
    if matrix.shape[1] != tensor.shape[mode]:
        raise ValueError(
            f"矩阵维度不匹配: matrix.shape[1]={matrix.shape[1]}, "
            f"tensor.shape[mode]={tensor.shape[mode]}"
        )
    
    perm = [mode] + [i for i in range(ndim) if i != mode]
    inv_perm = [0] * ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    
    tensor_permuted = np.transpose(tensor, axes=perm)
    mode_size = tensor.shape[mode]
    other_size = int(np.prod([tensor.shape[i] for i in range(ndim) if i != mode]))
    
    tensor_mat = tensor_permuted.reshape(mode_size, other_size)
    result_mat = matrix @ tensor_mat
    
    new_shape = [matrix.shape[0]] + [tensor.shape[i] for i in range(ndim) if i != mode]
    result_permuted = result_mat.reshape(new_shape)
    result = np.transpose(result_permuted, axes=inv_perm)
    
    return result


def tensor_mtimes(
    tensor: np.ndarray, 
    matrices: List[np.ndarray], 
    modes: List[int]
) -> np.ndarray:
    """
    在多个模式上依次执行张量-矩阵乘法
    
    参数:
        tensor: 输入张量
        matrices: 投影矩阵列表
        modes: 对应的模式列表
    
    返回:
        结果张量
    """
    result = tensor.copy()
    for matrix, mode in zip(matrices, modes):
        result = ttm(result, matrix, mode)
    return result


def tensor_mtimes_except(
    tensor: np.ndarray,
    matrices: List[np.ndarray],
    all_modes: List[int],
    exclude_mode: int
) -> np.ndarray:
    """
    在除指定模式外的所有模式上执行张量-矩阵乘法
    
    等价于 MATLAB: ttm(tensor, matrices, -exclude_mode)
    
    参数:
        tensor: 输入张量
        matrices: 投影矩阵列表（按模式顺序）
        all_modes: 所有模式列表
        exclude_mode: 要排除的模式
    
    返回:
        结果张量
    """
    result = tensor.copy()
    for i, mode in enumerate(all_modes):
        if mode != exclude_mode:
            result = ttm(result, matrices[i], mode)
    return result


def n_mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """
    n-mode 乘积（与 ttm 相同，学术文献常用术语）
    
    参考: Tensor Decompositions and Applications, Tamara G. Kolda and Brett W. Bader
    """
    return ttm(tensor, matrix, mode)


def reconstruct_from_modes(
    core_tensor: np.ndarray,
    factor_matrices: List[np.ndarray]
) -> np.ndarray:
    """
    从核心张量和因子矩阵重构原始张量
    
    参数:
        core_tensor: 核心张量（降维后的张量）
        factor_matrices: 因子矩阵列表（每个模式一个）
    
    返回:
        重构的张量
    """
    result = core_tensor.copy()
    for i, matrix in enumerate(factor_matrices):
        result = ttm(result, matrix.T, i)
    return result
