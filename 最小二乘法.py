import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(2026)
def generate_research_data(n_samples=500, true_beta=None, noise_sd=1.0):
    """
    生成符合线性模型假设的模拟研究数据。
    
    理论模型: Y = β₀ + β₁X₁ + β₂X₂ + ε,  其中 ε ~ N(0, σ²)
    
    参数
    ----------
    n_samples : int, optional
        样本量大小 (默认 500，满足大样本渐近性质分析需求)
    true_beta : array-like, optional
        真实参数向量 [β₀, β₁, β₂]，若为 None 则使用默认设定
    noise_sd : float, optional
        误差项的标准差 σ，用于控制信噪比
        
    返回
    -------
    df : pd.DataFrame
        包含解释变量、响应变量及元数据的结构化数据框
    """
    # 设定默认参数：截距项 2.0，斜率系数 1.5 和 -0.8
    if true_beta is None:
        true_beta = np.array([2.0, 1.5, -0.8])
    
    # 生成解释变量：假设 X₁, X₂ 服从标准正态分布且相互独立
    # 在实际研究中，此处可替换为真实数据的分布特征（如对数正态、泊松等）
    X1 = np.random.normal(loc=0, scale=1, size=n_samples)
    X2 = np.random.normal(loc=0, scale=1, size=n_samples)
    
    # 生成误差项：满足独立同分布 (i.i.d.) 的正态假设
    epsilon = np.random.normal(loc=0, scale=noise_sd, size=n_samples)
    
    # 根据结构方程计算响应变量 (矩阵运算提升效率)
    # Y = Xβ + ε
    X_matrix = np.column_stack([np.ones(n_samples), X1, X2])  # 添加截距列
    Y = X_matrix @ true_beta + epsilon
    
    # 构建 pandas DataFrame，赋予变量语义化标签
    # 使用带标签的数据结构有利于后续的分组分析与模型接口对接
    df = pd.DataFrame({
        'intercept': 1,  # 辅助列，用于理论推导展示
        'education_years': X1,      # 模拟变量：受教育年限
        'work_experience': X2,      # 模拟变量：工作年限
        'log_wage': Y               # 响应变量：对数工资
    })
    
    # 记录数据生成参数作为元数据 (Meta-information)
    df.attrs['dgp_params'] = {
        'true_coefficients': true_beta,
        'noise_std': noise_sd,
        'sample_size': n_samples
    }
    
    return df

# 执行数据生成
research_df = generate_research_data(n_samples=500, noise_sd=1.0)


# =============================================================================
# 2. 描述性统计与数据探索 (EDA)
# =============================================================================

# 输出核心统计量：均值、标准差、分位数等
# 在正式建模前，检查数据分布是统计推断的必要步骤
print("=== 描述性统计摘要 ===")
print(research_df[['education_years', 'work_experience', 'log_wage']].describe())

# 计算样本协方差矩阵，初步判断变量间线性关系
# 注意：pandas 默认计算无偏估计 (ddof=1)
print("\n=== 样本协方差矩阵 ===")
print(research_df[['education_years', 'work_experience', 'log_wage']].cov())


# =============================================================================
# 3. 参数估计：普通最小二乘法 (OLS) 的矩阵实现
# =============================================================================

def estimate_ols_numpy(df, outcome_var, predictor_vars):
    """
    使用 NumPy 线性代数接口实现 OLS 估计量：β̂ = (X'X)⁻¹X'Y
    
    参数
    ----------
    df : pd.DataFrame
        输入数据框
    outcome_var : str
        因变量列名
    predictor_vars : list of str
        自变量列名列表（应包含截距项或已预处理）
        
    返回
    -------
    beta_hat : np.ndarray
        估计的参数向量
    """
    # 提取设计矩阵 X 与响应向量 Y，转换为 ndarray 以启用向量化运算
    X = df[predictor_vars].to_numpy()
    Y = df[outcome_var].to_numpy().reshape(-1, 1)  # 确保维度为 (n, 1)
    
    # 计算 (X'X)⁻¹，使用 np.linalg.inv 求逆
    # 实际研究中建议使用 np.linalg.solve 以提高数值稳定性
    XtX_inv = np.linalg.inv(X.T @ X)
    
    # 计算 OLS 估计量
    beta_hat = XtX_inv @ X.T @ Y
    
    return beta_hat.flatten()  # 展平为一维数组便于阅读

# 定义模型公式：log_wage ~ intercept + education + experience
predictors = ['intercept', 'education_years', 'work_experience']
outcome = 'log_wage'

# 执行估计
estimated_coeffs = estimate_ols_numpy(research_df, outcome, predictors)

# 输出估计结果与真实参数对比
print("\n=== 参数估计结果对比 ===")
true_params = research_df.attrs['dgp_params']['true_coefficients']
results_summary = pd.DataFrame({
    'Parameter': ['Intercept', 'Edu_Coeff', 'Exp_Coeff'],
    'True_Value': true_params,
    'Estimated_Value': estimated_coeffs,
    'Bias': estimated_coeffs - true_params
})
print(results_summary.to_string(index=False))


# =============================================================================
# 4. 学术级可视化：残差诊断与拟合效果
# =============================================================================

def plot_regression_diagnostics(df, y_true, y_pred, title_prefix="Model"):
    """
    绘制回归模型的诊断图形：拟合值 vs 真实值 及 残差直方图。
    
    设计原则：
    - 使用面向对象接口 (OO API) 以精细控制图形元素
    - 预留字体与线宽参数以符合期刊投稿规范
    """
    # 创建子图布局：1 行 2 列，共享高度，指定画布大小 (英寸)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 5), dpi=300)
    
    # --- 子图 1: 预测值与实际值散点图 ---
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.5, s=20, color='steelblue', edgecolors='white')
    # 添加 45 度参考线 (y=x)，用于评估拟合优度
    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5, label='Perfect Fit')
    ax1.set_xlabel('Observed Values', fontsize=10)
    ax1.set_ylabel('Predicted Values', fontsize=10)
    ax1.set_title(f'{title_prefix}: Fit Assessment', fontsize=12, fontweight='bold')
    ax1.legend(frameon=False)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # --- 子图 2: 残差分布直方图 (检验正态性假设) ---
    ax2 = axes[1]
    residuals = y_true - y_pred
    # density=True 使直方图面积归一化，便于叠加理论密度曲线
    ax2.hist(residuals, bins=30, density=True, alpha=0.7, color='salmon', edgecolor='black')
    
    # 叠加理论正态分布曲线作为参考
    from scipy import stats
    x_grid = np.linspace(residuals.min(), residuals.max(), 100)
    ax2.plot(x_grid, stats.norm.pdf(x_grid, loc=residuals.mean(), scale=residuals.std()), 
             'k-', linewidth=2, label='Normal Reference')
    ax2.set_xlabel('Residuals', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)
    ax2.set_title('Residual Distribution Check', fontsize=12, fontweight='bold')
    ax2.legend(frameon=False)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    # 自动调整子图间距，防止标签重叠
    plt.tight_layout()
    return fig, axes

# 计算拟合值并调用绘图函数
fitted_values = research_df[predictors].to_numpy() @ estimated_coeffs
fig, axs = plot_regression_diagnostics(
    research_df, 
    y_true=research_df[outcome].to_numpy(), 
    y_pred=fitted_values,
    title_prefix="OLS Simulation"
)

# 保存图形：使用矢量格式 (PDF/EPS) 确保论文排版清晰度
# bbox_inches='tight' 自动裁剪多余白边
plt.savefig("regression_diagnostics.pdf", format='pdf', bbox_inches='tight')
print("\n[系统提示] 诊断图形已保存为 'regression_diagnostics.pdf'")

# 显示图形 (在交互式环境中)
plt.show()