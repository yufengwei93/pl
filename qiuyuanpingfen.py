import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 自动识别列名
# =========================
def find_col(keywords):
    for col in df.columns:
        for k in keywords:
            if k.lower() in col.lower():
                return col
    return None

player_col = find_col(['player', 'name'])
position_col = find_col(['position', 'pos'])

goals_col = find_col(['goal'])
assists_col = find_col(['assist'])
shots_col = find_col(['shot'])
passes_col = find_col(['pass'])
tackles_col = find_col(['tackle'])
interceptions_col = find_col(['interception'])
saves_col = find_col(['save'])
conceded_col = find_col(['conceded'])
clean_col = find_col(['clean'])

# =========================
# 3. 补缺失列（防止报错）
# =========================
for col_name, col in zip(
    ['Goals','Assists','Shots','Passes','Tackles','Interceptions','Saves','Goals_Conceded','CleanSheets'],
    [goals_col, assists_col, shots_col, passes_col, tackles_col, interceptions_col, saves_col, conceded_col, clean_col]
):
    if col is None:
        df[col_name] = 0

df = df.fillna(0)

# =========================
# 4. 统一列名
# =========================
df['Goals'] = df[goals_col] if goals_col else df['Goals']
df['Assists'] = df[assists_col] if assists_col else df['Assists']
df['Shots'] = df[shots_col] if shots_col else df['Shots']
df['Passes'] = df[passes_col] if passes_col else df['Passes']
df['Tackles'] = df[tackles_col] if tackles_col else df['Tackles']
df['Interceptions'] = df[interceptions_col] if interceptions_col else df['Interceptions']
df['Saves'] = df[saves_col] if saves_col else df['Saves']
df['Goals_Conceded'] = df[conceded_col] if conceded_col else df['Goals_Conceded']
df['CleanSheets'] = df[clean_col] if clean_col else df['CleanSheets']

# =========================
# 5. 归一化（关键🔥）
# =========================
features = [
    'Goals','Assists','Shots','Passes',
    'Tackles','Interceptions','Saves',
    'Goals_Conceded','CleanSheets'
]

scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[features])
scaled_df = pd.DataFrame(scaled, columns=features)

# =========================
# 6. 定义评分函数
# =========================
def calculate_score(row, pos):

    pos = str(pos).upper()

    if 'GK' in pos:
        return 0.5*row['Saves'] + 0.3*row['CleanSheets'] - 0.2*row['Goals_Conceded']

    elif 'DF' in pos:
        return 0.4*row['Tackles'] + 0.3*row['Interceptions'] + 0.2*row['Passes'] - 0.1*row['Goals_Conceded']

    elif 'MF' in pos:
        return 0.3*row['Assists'] + 0.3*row['Passes'] + 0.2*row['Goals'] + 0.2*row['Tackles']

    elif 'FW' in pos:
        return 0.5*row['Goals'] + 0.2*row['Shots'] + 0.2*row['Assists'] + 0.1*row['Passes']

    else:
        return row.mean()

# =========================
# 7. 计算评分
# =========================
scores = []
for i in range(len(df)):
    pos = df.iloc[i][position_col] if position_col else ''
    score = calculate_score(scaled_df.iloc[i], pos)
    scores.append(score)

df['Final_Score'] = scores

# =========================
# 8. 输出CSV文件（核心🔥）
# =========================
output_cols = [col for col in [player_col, position_col] if col is not None]
output_cols.append('Final_Score')

df[output_cols].to_csv('player_scores.csv', index=False)

print("✅ 已生成文件：player_scores.csv")

# =========================
# 9. （可选）查看Top球员
# =========================
print("\nTop 10 球员：")
print(df.sort_values(by='Final_Score', ascending=False)[output_cols].head(10))