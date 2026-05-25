import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
player_col = find_col(['name', 'player'])

# =========================
# 3. 数据清洗
# =========================
df.fillna(0, inplace=True)

# 特征列表（核心能力）
features = [goals_col, assist_col, shots_col, passes_col, tackle_col]

# =========================
# =========================
# 5.3.1 高水平 vs 普通球员
# =========================
# =========================
df_sorted = df.sort_values(by=goals_col, ascending=False)

top = df_sorted.head(int(len(df) * 0.2))
bottom = df_sorted.tail(int(len(df) * 0.2))

top_mean = top[features].mean()
bottom_mean = bottom[features].mean()

x = np.arange(len(features))

plt.figure(figsize=(10,6))
plt.bar(x - 0.2, top_mean, width=0.4, label='Top Players')
plt.bar(x + 0.2, bottom_mean, width=0.4, label='Bottom Players')

plt.xticks(x, features, rotation=30)
plt.ylabel("Average Value")
plt.title("Top vs Bottom Players Comparison")
plt.legend()
plt.tight_layout()
plt.show()

# =========================
# =========================
# 5.3.2 不同类型球员对比
# =========================
# =========================
def classify(row):
    attack = row[goals_col] + row[assist_col]
    
    if intercept_col:
        defense = row[tackle_col] + row[intercept_col]
    else:
        defense = row[tackle_col]

    if attack > defense:
        return "Attacker"
    elif defense > attack:
        return "Defender"
    else:
        return "Balanced"

df['Type'] = df.apply(classify, axis=1)

type_mean = df.groupby('Type')[features].mean()

plt.figure(figsize=(10,6))
type_mean.T.plot(kind='bar')

plt.title("Player Type Comparison")
plt.ylabel("Average Value")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# =========================
# =========================
# 5.3.3 攻防能力分布散点图
# =========================
# =========================
attack = df[goals_col] + df[assist_col]

if intercept_col:
    defense = df[tackle_col] + df[intercept_col]
else:
    defense = df[tackle_col]

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=attack,
    y=defense,
    alpha=0.6
)

plt.xlabel("Attack Ability (Goals + Assists)")
plt.ylabel("Defense Ability (Tackles + Interceptions)")
plt.title("Player Distribution: Attack vs Defense")

plt.tight_layout()
plt.show()

# =========================
# =========================
# ⭐ 加分图：类型分布
# =========================
# =========================
plt.figure(figsize=(8,6))

sns.scatterplot(
    x=attack,
    y=defense,
    hue=df['Type'],
    alpha=0.7
)

plt.xlabel("Attack Ability")
plt.ylabel("Defense Ability")
plt.title("Player Types Distribution")

plt.legend()
plt.tight_layout()
plt.show()