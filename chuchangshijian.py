import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 自动识别球员名称列（避免报错）
# =========================
player_col = None
for col in df.columns:
    if 'player' in col.lower():
        player_col = col
        break

if player_col is None:
    player_col = df.columns[0]  # 兜底

# =========================
# 3. 确保关键列存在
# =========================
for col in ['Minutes', 'Goals', 'Assists']:
    if col not in df.columns:
        df[col] = 0

# 去除缺失值
df = df.fillna(0)

# =========================
# 4. 构造效率指标（核心🔥）
# =========================
df['Goals_per_90'] = df['Goals'] / (df['Minutes'] / 90 + 1e-6)
df['Assists_per_90'] = df['Assists'] / (df['Minutes'] / 90 + 1e-6)

# =========================
# 5. 输出基本信息
# =========================
print("数据样例：")
print(df[[player_col, 'Minutes', 'Goals', 'Goals_per_90']].head())

# =========================
# 6. 相关性分析
# =========================
print("\n相关性分析：")
print("Minutes vs Goals:", df['Minutes'].corr(df['Goals']))
print("Minutes vs Assists:", df['Minutes'].corr(df['Assists']))
print("Minutes vs Goals_per_90:", df['Minutes'].corr(df['Goals_per_90']))

# =========================
# 7. 可视化（散点图）
# =========================

# 图1：Minutes vs Goals
plt.figure()
plt.scatter(df['Minutes'], df['Goals'])
plt.xlabel("Minutes Played")
plt.ylabel("Goals")
plt.title("Minutes vs Goals")
plt.show()

# 图2：Minutes vs Assists
plt.figure()
plt.scatter(df['Minutes'], df['Assists'])
plt.xlabel("Minutes Played")
plt.ylabel("Assists")
plt.title("Minutes vs Assists")
plt.show()

# 图3：Minutes vs Efficiency（重点🔥）
plt.figure()
plt.scatter(df['Minutes'], df['Goals_per_90'])
plt.xlabel("Minutes Played")
plt.ylabel("Goals per 90")
plt.title("Minutes vs Efficiency")
plt.show()

# =========================
# 8. 找“高效替补球员”（加分🔥）
# =========================
impact_players = df[
    (df['Minutes'] < df['Minutes'].quantile(0.25)) &
    (df['Goals_per_90'] > df['Goals_per_90'].quantile(0.75))
]

print("\n高效替补球员：")
print(impact_players[[player_col, 'Minutes', 'Goals', 'Goals_per_90']])

# =========================
# 9. 找“低效主力球员”（反例分析🔥）
# =========================
low_efficiency_players = df[
    (df['Minutes'] > df['Minutes'].quantile(0.6)) &
    (df['Goals_per_90'] < df['Goals_per_90'].quantile(0.4))
]

print("\n低效主力球员：")
print(low_efficiency_players[[player_col, 'Minutes', 'Goals', 'Goals_per_90']])

# =========================
# 10. （可选）保存结果
# =========================
df.to_csv('minutes_analysis_result.csv', index=False)