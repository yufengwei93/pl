import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 选择数值型数据
# =========================
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# 可选：删除缺失值
numeric_df = numeric_df.dropna()

# =========================
# 3. 数据标准化（非常重要）
# =========================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_df)

# =========================
# 4. PCA降维
# =========================
pca = PCA()
pca_result = pca.fit_transform(scaled_data)

# =========================
# 5. 输出解释方差比
# =========================
print("各主成分解释方差比：")
print(pca.explained_variance_ratio_)

print("累计解释方差比：")
print(pca.explained_variance_ratio_.cumsum())

# =========================
# 6. 绘制解释方差图（论文用）
# =========================
plt.figure()
plt.plot(pca.explained_variance_ratio_, marker='o')
plt.title("Explained Variance Ratio")
plt.xlabel("Principal Component")
plt.ylabel("Variance Ratio")
plt.show()

# =========================
# 7. PCA二维可视化（重点🔥）
# =========================
plt.figure()
plt.scatter(pca_result[:, 0], pca_result[:, 1])

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Result (2D Projection)")
plt.show()