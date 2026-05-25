import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv('epl_player_stats_24_25.csv')

# =========================
# 2. 自动识别列名（避免报错🔥）
# =========================
def find_col(keywords):
    for col in df.columns:
        for k in keywords:
            if k.lower() in col.lower():
                return col
    return None

position_col = find_col(['position', 'pos'])
saves_col = find_col(['save'])
conceded_col = find_col(['conceded'])
clean_col = find_col(['clean'])

# 如果缺失则补列
if saves_col is None:
    df['Saves'] = 0
    saves_col = 'Saves'

if conceded_col is None:
    df['Goals_Conceded'] = 0
    conceded_col = 'Goals_Conceded'

if clean_col is None:
    df['Clean_Sheets'] = 0
    clean_col = 'Clean_Sheets'

# =========================
# 3. 提取门将数据
# =========================
if position_col:
    gk_df = df[df[position_col].str.contains('GK', case=False, na=False)]
else:
    print("⚠️ 未找到Position列，默认使用全部数据")
    gk_df = df.copy()

# =========================
# 4. 构造门将效率指标🔥
# =========================
gk_df['Save_Rate'] = gk_df[saves_col] / (gk_df[saves_col] + gk_df[conceded_col] + 1e-6)

# =========================
# 5. 输出基本信息
# =========================
print("门将数据：")
print(gk_df[[saves_col, conceded_col, clean_col, 'Save_Rate']].head())

# =========================
# 6. 相关性分析
# =========================
print("\n=== 门将相关性分析 ===")
print("Saves vs Goals Conceded:", gk_df[saves_col].corr(gk_df[conceded_col]))
print("Saves vs Clean Sheets:", gk_df[saves_col].corr(gk_df[clean_col]))

# =========================
# 7. 可视化分析
# =========================

# 扑救 vs 失球
plt.figure()
plt.scatter(gk_df[saves_col], gk_df[conceded_col])
plt.xlabel("Saves")
plt.ylabel("Goals Conceded")
plt.title("Saves vs Goals Conceded")
plt.show()

# 扑救 vs 零封
plt.figure()
plt.scatter(gk_df[saves_col], gk_df[clean_col])
plt.xlabel("Saves")
plt.ylabel("Clean Sheets")
plt.title("Saves vs Clean Sheets")
plt.show()

# =========================
# 8. 门将效率排名（加分🔥）
# =========================
top_gk = gk_df.sort_values(by='Save_Rate', ascending=False).head(10)

print("\n高效门将（Save Rate）：")
print(top_gk[[saves_col, conceded_col, clean_col, 'Save_Rate']])

# =========================
# 9. 分布图（加分🔥）
# =========================
plt.figure()
plt.hist(gk_df['Save_Rate'], bins=10)
plt.title("Goalkeeper Save Rate Distribution")
plt.xlabel("Save Rate")
plt.ylabel("Count")
plt.show()

# =========================
# 10. （可选）保存结果
# =========================
gk_df.to_csv('goalkeeper_analysis_result.csv', index=False)