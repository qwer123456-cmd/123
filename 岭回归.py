import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. 数据生成 (模拟多重共线性场景)
# ==========================================
np.random.seed(42)  # 保证结果可复现
n_samples = 100
n_features = 5

# 生成基础特征
X = np.random.rand(n_samples, n_features) * 10

# 人为制造多重共线性：让第 2 列和第 3 列高度相关
X[:, 2] = X[:, 1] * 0.8 + np.random.randn(n_samples) * 0.1

# 生成真实的系数 (假设真实模型)
true_beta = np.array([1.5, -2.0, 3.0, 0.5, -1.0])
true_intercept = 5.0

# 生成目标变量 y (加入噪声)
y = X @ true_beta + true_intercept + np.random.randn(n_samples) * 2

# ==========================================
# 2. 数据预处理 (关键步骤：中心化)
# ==========================================
# 正如白板上所写：y* = y - y_bar, X* = X - X_bar
# 岭回归对特征的尺度非常敏感，因此标准化/中心化是必须的
X_mean = X.mean(axis=0)
y_mean = y.mean()

X_centered = X - X_mean
y_centered = y - y_mean

# ==========================================
# 3. 手动实现岭回归 
# ==========================================
def ridge_closed_form(X, y, lambda_val):
    """
    根据公式 beta = (X^T X + lambda * I)^{-1} X^T y 计算系数
    注意：这里假设数据已经中心化，因此不需要计算截距 beta_0
    """
    n, p = X.shape
    # 单位矩阵 I (p x p)
    I = np.eye(p)
    
    # 矩阵运算
    XtX = X.T @ X
    Xty = X.T @ y
    
    # 解析解
    beta_hat = np.linalg.inv(XtX + lambda_val * I) @ Xty
    
    return beta_hat

# ==========================================
# 4. 实验：不同 lambda 下的系数变化
# ==========================================
# 设置一系列 lambda 值 (对数空间，从 0.01 到 100)
lambdas = np.logspace(-2, 2, 100)
coefs_path = []

for l in lambdas:
    beta = ridge_closed_form(X_centered, y_centered, l)
    coefs_path.append(beta)

coefs_path = np.array(coefs_path)

# ==========================================
# 5. 验证：与 Scikit-Learn 对比
# ==========================================
# 选取一个特定的 lambda 进行验证
test_lambda = 1.0
beta_manual = ridge_closed_form(X_centered, y_centered, test_lambda)

# Sklearn 的 Ridge 实现 (设置 solver 为精确解 'svd' 或 'cholesky')
ridge_sk = Ridge(alpha=test_lambda, fit_intercept=False) # 因为我们要传入已中心化的数据
ridge_sk.fit(X_centered, y_centered)
beta_sklearn = ridge_sk.coef_

print(f"--- 验证 lambda = {test_lambda} ---")
print(f"手动实现系数：{beta_manual}")
print(f"Sklearn 系数：{beta_sklearn}")
print(f"误差范数：{np.linalg.norm(beta_manual - beta_sklearn):.2e}")

# 计算截距 (根据白板推导：beta_0 = y_bar - X_bar @ beta)
intercept_manual = y_mean - X_mean @ beta_manual
print(f"还原后的截距：{intercept_manual:.4f} (真实值：{true_intercept})")

# ==========================================
# 6. 可视化：岭迹图 (Ridge Trace)
# ==========================================
plt.figure(figsize=(10, 6))
for i in range(n_features):
    plt.plot(lambdas, coefs_path[:, i], label=f'Coefficient {i}')

plt.xscale('log')  # lambda 通常在对数尺度下观察
plt.xlabel('Regularization Strength (lambda)')
plt.ylabel('Coefficient Value')
plt.title('Ridge Regression Coefficients vs. Lambda')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.show()