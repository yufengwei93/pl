import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 选择关键变量（可根据你的数据列名调整）
# =========================
selected_cols = [
    'Goals',
    'Assists',
    'Shots',
    'Shots On Target',
    'Passes',
    'Successful Passes',
    'Tackles',
    'Interceptions',
    'Rating'
]

# 确保列存在（防止报错）
selected_cols = [col for col in selected_cols if col in df.columns]

# 提取数据
data = df[selected_cols]

# =========================
# 3. 计算皮尔逊相关系数矩阵
# =========================
corr_matrix = data.corr(method='pearson')

# 输出矩阵（可写入论文）
print("皮尔逊相关系数矩阵：")
print(corr_matrix)

# =========================
# 4. 绘制热力图（论文推荐版）
# =========================
plt.figure(figsize=(10, 8))

# 使用imshow绘制
plt.imshow(corr_matrix)

# 添加颜色条
plt.colorbar()

# 设置坐标轴
plt.xticks(range(len(selected_cols)), selected_cols, rotation=45, ha='right')
plt.yticks(range(len(selected_cols)), selected_cols)

# 标题
plt.title("Pearson Correlation Matrix (Selected Features)")

# 自动调整布局
plt.tight_layout()

# 显示图像
plt.show()