import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#设置随机种子可复现
np.random.seed(42)

#1,生成 synthetic 数据（随机数）
true_mu =5.0 #真实均值
true_sigma=1.0 #已经标准差
n_data =100 #样本量

#生成观测数据D
data = np.random.normal(loc=true_mu, scale=true_sigma, size=n_data)

#定义后验分布 （Log Posterior）

def log_likelihood(mu, data, sigma):
    return -0.5*np.sum(((data-mu/sigma)**2)-len(data)*np.log(sigma)-0.5 * len(data) * np.log(2 * np.pi))
def log_prior(mu,prior_mean,prior_std):
    return -0.5 * ((mu - prior_mean) / prior_std)**2 - np.log(prior_std) - 0.5 * np.log(2 * np.pi)
def log_posterior(mu,data,sigma,prior_mean,prior_std):
    return log_likelihood(mu, data, sigma) + log_prior(mu, prior_mean, prior_std)                 

#Metropolis-Hastings 采样器
def metropolis_hastings_inference(data,sigma,n_iterations,proposal_std,prior_mean,prior_std):
    #初始化参数 mu
    current_mu = 0.0
    samples = []
    accept_count = 0
    
    # 计算当前对数后验
    current_log_post = log_posterior(current_mu, data, sigma, prior_mean, prior_std)
    
    print(f"开始 MH 采样，迭代次数：{n_iterations}...")
    
    for i in range(n_iterations):
        # --- 步骤 1: 提议 (Proposal) ---
        # 对称提议分布：高斯随机游走
        proposed_mu = current_mu + np.random.normal(0, proposal_std)
        
        # --- 步骤 2: 计算接受率 (Acceptance Ratio) ---
        # 计算新点的对数后验
        proposed_log_post = log_posterior(proposed_mu, data, sigma, prior_mean, prior_std)
        
        # 计算对数接受率 log(alpha) = log(p_new) - log(p_old)
        # 因为是对称提议，q 抵消了
        log_alpha = proposed_log_post - current_log_post
        
        # --- 步骤 3: 接受/拒绝决策 ---
        # 在 log 空间比较：log(u) < log(alpha)
        # 等价于 u < alpha
        if np.log(np.random.rand()) < log_alpha:
            current_mu = proposed_mu
            current_log_post = proposed_log_post
            accept_count += 1
        # 否则拒绝，保持 current_mu 不变
        
        samples.append(current_mu)
        
    accept_rate = accept_count / n_iterations
    print(f"采样结束。接受率：{accept_rate:.2%}")
    
    return np.array(samples)

# ==========================================
# 4. 运行与可视化
# ==========================================

# 超参数设置
n_iter = 5000
proposal_std = 0.5  # 提议分布的标准差 (步长)
prior_mean = 0.0
prior_std = 10.0

# 运行采样
samples = metropolis_hastings_inference(data, true_sigma, n_iter, proposal_std, prior_mean, prior_std)

# 丢弃 Burn-in (前 1000 个样本)
burn_in = 1000
samples_post = samples[burn_in:]

# 绘图
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# 图 1: 原始数据分布
axs[0, 0].hist(data, bins=20, alpha=0.6, color='skyblue', edgecolor='black')
axs[0, 0].axvline(true_mu, color='r', linestyle='--', linewidth=2, label=f'真实均值={true_mu}')
axs[0, 0].set_title('观测数据分布')
axs[0, 0].legend()

# 图 2: 采样轨迹 (Trace Plot)
axs[0, 1].plot(samples, alpha=0.5)
axs[0, 1].axvline(burn_in, color='r', linestyle='--', label='Burn-in 截止')
axs[0, 1].axhline(true_mu, color='k', linestyle=':', linewidth=2, label='真实值')
axs[0, 1].set_title('MCMC 采样轨迹 (包含 Burn-in)')
axs[0, 1].legend()

# 图 3: 后验分布直方图
axs[1, 0].hist(samples_post, bins=50, density=True, alpha=0.6, color='green', edgecolor='black', label='MH 采样后验')
# 计算理论后验均值 (共轭先验解析解用于对比)
# 后验精度 = 先验精度 + 数据精度 * n
# 后验均值 = (先验精度*先验均值 + 数据精度*sum(data)) / 后验精度
prior_prec = 1 / prior_std**2
data_prec = 1 / true_sigma**2
post_prec = prior_prec + n_data * data_prec
post_mean_theory = (prior_prec * prior_mean + data_prec * np.sum(data)) / post_prec
post_std_theory = np.sqrt(1 / post_prec)

x = np.linspace(min(samples_post), max(samples_post), 100)
from scipy.stats import norm
axs[1, 0].plot(x, norm.pdf(x, post_mean_theory, post_std_theory), 'r-', lw=2, label='理论后验分布')
axs[1, 0].axvline(true_mu, color='k', linestyle='--', label='真实参数值')
axs[1, 0].set_title('后验分布估计 vs 理论解')
axs[1, 0].legend()

# 图 4: 自相关图 (检查样本独立性)
axs[1, 1].acorr(samples_post - np.mean(samples_post), maxlags=50)
axs[1, 1].set_title('样本自相关图 (ACF)')

plt.tight_layout()
plt.show()

# 输出统计结果
print(f"真实参数 mu: {true_mu}")
print(f"MH 估计均值：{np.mean(samples_post):.4f}")
print(f"MH 估计标准差：{np.std(samples_post):.4f}")
