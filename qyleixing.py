import pandas as pd

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 防止缺失列报错（自动补0）
# =========================
cols = ['Goals', 'Assists', 'Shots', 'Passes',
        'Tackles', 'Interceptions', 'Minutes', 'Saves']

for col in cols:
    if col not in df.columns:
        df[col] = 0

# =========================
# 3. 构造效率指标
# =========================
df['Goal_Efficiency'] = df['Goals'] / (df['Shots'] + 1)   # 防止除0

# =========================
# 4. 计算分位数阈值（更科学）
# =========================
g_q = df['Goals'].quantile(0.75)
a_q = df['Assists'].quantile(0.75)
s_q = df['Shots'].quantile(0.75)
p_q = df['Passes'].quantile(0.75)
t_q = df['Tackles'].quantile(0.75)
i_q = df['Interceptions'].quantile(0.75)
eff_q = df['Goal_Efficiency'].quantile(0.75)
min_q = df['Minutes'].quantile(0.25)  # 替补 → 低时间

# =========================
# 5. 分类函数（核心🔥）
# =========================
def classify_player(row):

    # 门将（优先判断）
    if row['Saves'] > 0:
        return 'Goalkeeper'

    # 高效型（效率高）
    if row['Goal_Efficiency'] >= eff_q:
        return 'Efficient'

    # 替补爆发型（时间少但有贡献）
    if row['Minutes'] <= min_q and (row['Goals'] > 0 or row['Assists'] > 0):
        return 'Impact Player'

    # 进攻型
    if row['Goals'] >= g_q and row['Shots'] >= s_q:
        return 'Attacker'

    # 组织型
    if row['Assists'] >= a_q and row['Passes'] >= p_q:
        return 'Playmaker'

    # 防守型
    if row['Tackles'] >= t_q and row['Interceptions'] >= i_q:
        return 'Defender'

    # 默认：全能型
    return 'All-rounder'


# =========================
# 6. 应用分类
# =========================
df['Player_Type'] = df.apply(classify_player, axis=1)

# =========================
# 7. 输出结果
# =========================
print(df[['Player Name', 'Player_Type']].head())

print("\n各类型人数统计：")
print(df['Player_Type'].value_counts())