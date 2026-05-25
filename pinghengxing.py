import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 选择能力指标（自动适配）
# =========================
features = [
    'Goals', 'Assists', 'Shots',
    'Passes', 'Tackles', 'Interceptions'
]

# 保留存在的列
features = [col for col in features if col in df.columns]

data = df[features].fillna(0)

# =========================
# 3. 归一化（非常重要）
# =========================
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

scaled_df = pd.DataFrame(scaled_data, columns=features)

# =========================
# 4. 计算能力平衡性（方差）
# =========================
df['Balance_Score'] = scaled_df.var(axis=1)

# =========================
# 5. 自动识别球员列
# =========================
player_col = None
for col in df.columns:
    if 'player' in col.lower():
        player_col = col
        break

# =========================
# 6. 输出结果
# =========================
print(df[[player_col, 'Balance_Score']].head())

# =========================
# 7. 排序（最均衡 & 最偏科）
# =========================

# 最均衡（方差最小）
balanced_players = df.sort_values(by='Balance_Score').head(10)

print("\n最均衡球员：")
print(balanced_players[[player_col, 'Balance_Score']])

# 最偏科（方差最大）
unbalanced_players = df.sort_values(by='Balance_Score', ascending=False).head(10)

print("\n最偏科球员：")
print(unbalanced_players[[player_col, 'Balance_Score']])

# =========================
# 8. 可视化（分布图）
# =========================
plt.figure()
plt.hist(df['Balance_Score'], bins=20)
plt.title("Balance Score Distribution")
plt.xlabel("Balance Score")
plt.ylabel("Count")
plt.show()