import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi

# =========================
# 全局风格（论文推荐）
# =========================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv("epl_player_stats_24_25.csv")

# =========================
# 2. 自动识别列名（防报错）
# =========================
def find_col(possible_names):
    for name in possible_names:
        for col in df.columns:
            if name.lower() in col.lower():
                return col
    return None

goals_col = find_col(['goal'])
assist_col = find_col(['assist'])
shots_col = find_col(['shot'])
passes_col = find_col(['pass'])
tackle_col = find_col(['tackle'])
intercept_col = find_col(['intercept'])
team_col = find_col(['club', 'team'])
player_col = find_col(['name', 'player'])
position_col = find_col(['position'])

# =========================
# 3. 数据清洗
# =========================
df.fillna(0, inplace=True)

# 统一特征
features = [goals_col, assist_col, shots_col, passes_col, tackle_col]

# =========================
# =========================
# 5.1 球员能力指标可视化
# =========================
# =========================

# =========================
# 5.1.1 雷达图
# =========================
player_name = df[player_col].iloc[0]   # 可改成指定球员
player = df[df[player_col] == player_name].iloc[0]

# 归一化
df_norm = df.copy()
for col in features:
    df_norm[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min() + 1e-6)

player_norm = df_norm[df_norm[player_col] == player_name].iloc[0]

values = [player_norm[f] for f in features]
values += values[:1]

angles = [n / float(len(features)) * 2 * pi for n in range(len(features))]
angles += angles[:1]

plt.figure(figsize=(6,6))
plt.polar(angles, values)
plt.fill(angles, values, alpha=0.3)

plt.xticks(angles[:-1], features)
plt.title(f"{player_name} Ability Radar")

plt.tight_layout()
plt.show()

# =========================
# 5.1.2 箱线图
# =========================
for f in features:
    plt.figure(figsize=(8,5))
    sns.boxplot(data=df, x=position_col, y=f)
    plt.title(f"{f} Distribution by Position")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


# =========================
# =========================
# 5.2 球队表现可视化
# =========================
# =========================

# =========================
# 5.2.1 球队攻防柱状图
# =========================
team_stats = df.groupby(team_col).agg({
    goals_col: 'sum',
    tackle_col: 'sum'
}).reset_index()

plt.figure(figsize=(12,6))
team_stats.set_index(team_col).plot(kind='bar')

plt.title("Team Attack vs Defense")
plt.ylabel("Total Count")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# =========================
# 5.2.1 补充：进攻趋势折线
# =========================
team_sorted = team_stats.sort_values(by=goals_col)

plt.figure(figsize=(10,5))
plt.plot(team_sorted[team_col], team_sorted[goals_col], marker='o')

plt.xticks(rotation=45)
plt.title("Team Goals Trend")

plt.tight_layout()
plt.show()

# =========================
# 5.2.2 排名 vs 指标（散点图）
# =========================
team_stats['rank'] = team_stats[goals_col].rank(ascending=False)

plt.figure(figsize=(8,6))
sns.scatterplot(
    data=team_stats,
    x=goals_col,
    y='rank'
)

plt.gca().invert_yaxis()
plt.xlabel("Goals")
plt.ylabel("Rank")
plt.title("Goals vs Team Rank")

plt.tight_layout()
plt.show()


# =========================
# ⭐ 加分：相关性热力图（强烈推荐放论文）
# =========================
corr_features = [goals_col, assist_col, shots_col, passes_col, tackle_col]

corr = df[corr_features].corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.show()