import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, accuracy_score

# 1. 数据生成 (模拟统计推断场景)
# 生成一个具有 10 个特征的二分类数据集，样本量为 1000
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, 
                           n_redundant=2, random_state=42)

# 2. 数据集划分 (训练集与测试集)
# 保持统计推断的有效性，需确保数据分布的一致性
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                    random_state=42, stratify=y)

# 3. 模型初始化
# criterion: 不纯度度量标准，'gini' 或 'entropy'
# max_depth: 预剪枝策略，控制模型复杂度，防止过拟合
# min_samples_split: 节点分裂所需的最小样本数，增强泛化能力
clf = DecisionTreeClassifier(criterion='gini', 
                             max_depth=5, 
                             min_samples_split=10, 
                             random_state=42)

# 4. 模型训练
clf.fit(X_train, y_train)

# 5. 模型预测与评估
y_pred = clf.predict(X_test)

print("模型准确率 (Accuracy): {:.4f}".format(accuracy_score(y_test, y_pred)))
print("\n分类报告 (Classification Report):")
print(classification_report(y_test, y_pred))

# 6. 特征重要性分析 (Feature Importance)
# 基于统计贡献度评估特征权重
feature_importance = clf.feature_importances_
print("\n特征重要性指数:")
for i, importance in enumerate(feature_importance):
    print(f"特征 {i}: {importance:.4f}")

# 7. 决策树可视化 (仅展示前几层以保证可读性)
plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=[f'Feature_{i}' for i in range(X.shape[1])], 
          class_names=['Class 0', 'Class 1'], filled=True, max_depth=3)
plt.title("Decision Tree Structure (Partial)")
plt.show()