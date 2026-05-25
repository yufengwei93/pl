import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 自动识别列
# =========================
def find_col(keywords):
    for col in df.columns:
        for k in keywords:
            if k.lower() in col.lower():
                return col
    return None

team_col = find_col(['team', 'club'])

goals_col = find_col(['goal'])
shots_col = find_col(['shot'])
passes_col = find_col(['pass'])
tackles_col = find_col(['tackle'])
interceptions_col = find_col(['interception'])
conceded_col = find_col(['conceded'])

# =========================
# 3. 补缺失列
# =========================
for col_name, col in zip(
    ['Goals','Shots','Passes','Tackles','Interceptions','Goals_Conceded'],
    [goals_col, shots_col, passes_col, tackles_col, interceptions_col, conceded_col]
):
    if col is None:
        df[col_name] = 0

df = df.fillna(0)

# =========================
# 4. 统一列名
# =========================
df['Goals'] = df[goals_col] if goals_col else df['Goals']
df['Shots'] = df[shots_col] if shots_col else df['Shots']
df['Passes'] = df[passes_col] if passes_col else df['Passes']
df['Tackles'] = df[tackles_col] if tackles_col else df['Tackles']
df['Interceptions'] = df[interceptions_col] if interceptions_col else df['Interceptions']
df['Goals_Conceded'] = df[conceded_col] if conceded_col else df['Goals_Conceded']

# =========================
# 5. 按球队聚合
# =========================
team_stats = df.groupby(team_col).mean(numeric_only=True)

# =========================
# 6. 构造指标
# =========================
team_stats['Attack'] = team_stats['Goals'] + team_stats['Shots']
team_stats['Defense'] = team_stats['Tackles'] + team_stats['Interceptions'] - team_stats['Goals_Conceded']
team_stats['Possession'] = team_stats['Passes']

# =========================
# 7. 归一化（核心🔥）
# =========================
scaler = MinMaxScaler()
scaled = scaler.fit_transform(team_stats[['Attack', 'Defense', 'Possession']])

scaled_df = pd.DataFrame(scaled, columns=['Attack', 'Defense', 'Possession'], index=team_stats.index)

# =========================
# 8. 分类函数（改进版🔥）
# =========================
def classify_team(row):
    values = {
        'Attacking': row['Attack'],
        'Defensive': row['Defense'],
        'Possession': row['Possession']
    }
    
    max_type = max(values, key=values.get)
    
    # 判断是否均衡（差距不大）
    if max(values.values()) - min(values.values()) < 0.2:
        return 'Balanced'
    
    return max_type

scaled_df['Team_Type'] = scaled_df.apply(classify_team, axis=1)

# =========================
# 9. 输出结果
# =========================
result = scaled_df[['Attack', 'Defense', 'Possession', 'Team_Type']]

print(result)

print("\n各类型数量：")
print(result['Team_Type'].value_counts())