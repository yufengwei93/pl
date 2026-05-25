import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 自动适配列名（避免报错🔥）
# =========================
def find_col(possible_names):
    for col in df.columns:
        for name in possible_names:
            if name.lower() in col.lower():
                return col
    return None

tackles_col = find_col(['tackle'])
interceptions_col = find_col(['interception'])
fouls_col = find_col(['foul'])
yellow_col = find_col(['yellow'])
red_col = find_col(['red'])

# 如果没找到就补0列（防止报错）
for col_name, var in zip(
    ['Tackles','Interceptions','Fouls','Yellow Cards','Red Cards'],
    [tackles_col, interceptions_col, fouls_col, yellow_col, red_col]
):
    if var is None:
        df[col_name] = 0

# 使用统一列名（便于后续处理）
df['Tackles'] = df[tackles_col] if tackles_col else df['Tackles']
df['Interceptions'] = df[interceptions_col] if interceptions_col else df['Interceptions']
df['Fouls'] = df[fouls_col] if fouls_col else df['Fouls']
df['Yellow Cards'] = df[yellow_col] if yellow_col else df['Yellow Cards']
df['Red Cards'] = df[red_col] if red_col else df['Red Cards']

df = df.fillna(0)

# =========================
# 3. 相关性分析（核心🔥）
# =========================
print("=== 相关性分析 ===")
print("Tackles vs Fouls:", df['Tackles'].corr(df['Fouls']))
print("Interceptions vs Fouls:", df['Interceptions'].corr(df['Fouls']))
print("Tackles vs Yellow Cards:", df['Tackles'].corr(df['Yellow Cards']))
print("Interceptions vs Yellow Cards:", df['Interceptions'].corr(df['Yellow Cards']))

# =========================
# 4. 散点图（论文用）
# =========================

# 抢断 vs 犯规
plt.figure()
plt.scatter(df['Tackles'], df['Fouls'])
plt.xlabel("Tackles")
plt.ylabel("Fouls")
plt.title("Tackles vs Fouls")
plt.show()

# 拦截 vs 犯规
plt.figure()
plt.scatter(df['Interceptions'], df['Fouls'])
plt.xlabel("Interceptions")
plt.ylabel("Fouls")
plt.title("Interceptions vs Fouls")
plt.show()

# 抢断 vs 黄牌（重点🔥）
plt.figure()
plt.scatter(df['Tackles'], df['Yellow Cards'])
plt.xlabel("Tackles")
plt.ylabel("Yellow Cards")
plt.title("Tackles vs Yellow Cards")
plt.show()

# =========================
# 5. 分组分析（加分🔥）
# =========================

# 按抢断分层（低/中/高）
df['Tackle_Level'] = pd.qcut(df['Tackles'], 3, labels=['Low', 'Medium', 'High'])

grouped = df.groupby('Tackle_Level')[['Fouls', 'Yellow Cards']].mean()

print("\n=== 分组分析 ===")
print(grouped)

# =========================
# 6. 分组可视化（柱状图）
# =========================
grouped.plot(kind='bar')

plt.title("Defense Level vs Fouls & Cards")
plt.ylabel("Average Value")

plt.show()

# =========================
# 7. （可选）保存结果
# =========================
df.to_csv('defense_foul_analysis_result.csv', index=False)