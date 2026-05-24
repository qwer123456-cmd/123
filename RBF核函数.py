# -*- coding: utf-8 -*-
"""
Spyder 中运行的 RBF 核矩阵可视化代码
"""
import numpy as np
import matplotlib.pyplot as plt

def rbf_kernel(x1, x2, sigma=1.0, l=1.0):
    """
    计算 RBF 核矩阵
    参数:
        x1, x2: 输入向量 (n_samples, n_features)
        sigma: 幅值参数
        l: 长度尺度参数
    返回:
        核矩阵 K (n_samples, n_samples)
    """
    sq_dist = np.sum(x1**2, axis=1).reshape(-1, 1) + np.sum(x2**2, axis=1) - 2 * np.dot(x1, x2.T)
    return sigma**2 * np.exp(-0.5 * sq_dist / l**2)

# 生成输入数据
x = np.linspace(-5, 5, 100).reshape(-1, 1)
K = rbf_kernel(x, x)

# 可视化
plt.figure(figsize=(8, 6))
plt.imshow(K, cmap='viridis', extent=[-5, 5, -5, 5])
plt.colorbar(label='核函数值')
plt.title("RBF 核矩阵 ($\sigma=1.0$, $l=1.0$)", fontsize=12)
plt.xlabel("输入 $x$"), plt.ylabel("输入 $x'$")
plt.grid(False)
plt.show()