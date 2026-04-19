import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体与负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def calculate_ablation_scores_and_rank():
    # 1. 读取消融实验评估数据
    data_path = "ablation_evaluation_results/data/ablation_metrics_report.csv"
    if not os.path.exists(data_path):
        print(f"❌ 找不到数据文件 {data_path}，请先运行消融评估脚本 (eval_ablation_comprehensive.py)。")
        return

    df = pd.read_csv(data_path)
    # 计算每个算法在所有场景和回合下的指标均值
    df_mean = df.groupby('Algorithm').mean(numeric_only=True).reset_index()

    # ==========================================
    # 数据支持层：打印物理原始数据均值
    # ==========================================
    print("\n" + "📊" * 25)
    print("      消融实验核心物理指标原始数据清单 (数据支持)      ")
    print("📊" * 25)
    print(
        f"{'算法名称':<20} | {'碰撞次数':<8} | {'TTC危险占比':<10} | {'间距误差(m)':<10} | {'平均Jerk':<8} | {'速度误差(m/s)':<10}")
    print("-" * 85)
    for _, row in df_mean.iterrows():
        print(f"{row['Algorithm']:<20} | {row['Collision_Count']:<12.2f} | {row['TTC_Below_3s_Pct']:>8.2f}% | "
              f"{row['Spacing_Error']:>11.2f} | {row['Avg_Jerk']:>10.2f} | {row['Speed_Error']:>12.2f}")
    print("-" * 85 + "\n")

    # 2. 定义评价维度与对应的负向指标 (越小越好)
    dimensions = {
        'Stability': ['Spacing_Error', 'Spacing_Std'],
        'Comfort': ['Avg_Jerk', 'Accel_RMS'],
        'Efficiency': ['Speed_Error']
    }

    # 维度权重设置
    weights = {
        'Safety': 0.40,
        'Stability': 0.30,
        'Comfort': 0.15,
        'Efficiency': 0.15
    }

    # 3. 极值归一化函数 (0-100分制，越小得分越高)
    def normalize_to_score(series):
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return pd.Series(100.0, index=series.index)
        return (max_val - series) / (max_val - min_val) * 100.0

    # 4. 计算各维度单项得分
    scores_df = pd.DataFrame({'Algorithm': df_mean['Algorithm']})

    # 安全性采用绝对扣分制（贴合工业标准）
    # 基础分 100，TTC<3s 每增加 1% 扣 2 分，每次碰撞扣 20 分
    safety_score = 100.0 - df_mean['TTC_Below_3s_Pct'] * 2.0 - df_mean['Collision_Count'] * 20.0
    scores_df['Safety'] = np.clip(safety_score, 0, 100)

    # 其他维度使用相对极值归一化
    for dim, metrics in dimensions.items():
        dim_score = np.zeros(len(df_mean))
        for m in metrics:
            dim_score += normalize_to_score(df_mean[m])
        scores_df[dim] = dim_score / len(metrics)

    # 5. 计算综合加权总分
    scores_df['Total_Score'] = (
            scores_df['Safety'] * weights['Safety'] +
            scores_df['Stability'] * weights['Stability'] +
            scores_df['Comfort'] * weights['Comfort'] +
            scores_df['Efficiency'] * weights['Efficiency']
    )

    # 按照总分降序排列
    scores_df = scores_df.sort_values(by='Total_Score', ascending=False).reset_index(drop=True)

    # ==========================================
    # 打印精美得分排行榜
    # ==========================================
    print("🏆" * 25)
    print("        消融实验综合性能得分排行榜        ")
    print("🏆" * 25)
    print(
        f"{'排名':<4} | {'消融组名称':<20} | {'综合总分':<8} | {'安全性(40%)':<10} | {'稳定性(30%)':<10} | {'舒适性(15%)':<10} | {'效率性(15%)':<10}")
    print("-" * 95)

    for i, row in scores_df.iterrows():
        medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f" {i + 1} "
        print(f" {medal:<3} | {row['Algorithm']:<20} | {row['Total_Score']:>6.2f}分 | "
              f"{row['Safety']:>8.2f}分 | {row['Stability']:>8.2f}分 | "
              f"{row['Comfort']:>8.2f}分 | {row['Efficiency']:>8.2f}分")
    print("-" * 95)

    # 生成堆叠图
    plot_ablation_stacked_bar(scores_df, weights)


def plot_ablation_stacked_bar(scores_df, weights):
    plot_df = scores_df.copy()

    # 计算各项对总分的实际贡献值
    plot_df['Safety_Contribution'] = plot_df['Safety'] * weights['Safety']
    plot_df['Stability_Contribution'] = plot_df['Stability'] * weights['Stability']
    plot_df['Comfort_Contribution'] = plot_df['Comfort'] * weights['Comfort']
    plot_df['Efficiency_Contribution'] = plot_df['Efficiency'] * weights['Efficiency']

    algorithms = plot_df['Algorithm'].tolist()
    safety_vals = plot_df['Safety_Contribution'].values
    stability_vals = plot_df['Stability_Contribution'].values
    comfort_vals = plot_df['Comfort_Contribution'].values
    efficiency_vals = plot_df['Efficiency_Contribution'].values

    fig, ax = plt.subplots(figsize=(10, 7))

    # 使用更加学术且区分度高的配色
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f1c40f']

    p1 = ax.bar(algorithms, safety_vals, label='安全性贡献 (40%)', color=colors[0], width=0.45)
    p2 = ax.bar(algorithms, stability_vals, bottom=safety_vals, label='稳定性贡献 (30%)', color=colors[1], width=0.45)
    p3 = ax.bar(algorithms, comfort_vals, bottom=safety_vals + stability_vals, label='舒适性贡献 (15%)',
                color=colors[2], width=0.45)
    p4 = ax.bar(algorithms, efficiency_vals, bottom=safety_vals + stability_vals + comfort_vals,
                label='效率性贡献 (15%)', color=colors[3], width=0.45)

    # 在柱体顶部标注总分
    for i, total in enumerate(plot_df['Total_Score']):
        ax.text(i, total + 1.5, f"{total:.1f}分", ha='center', va='bottom', fontweight='bold', fontsize=13)

    ax.set_ylabel('综合性能得分 (0-100)', fontsize=14, fontweight='bold')
    ax.set_title('消融模块得分构成对比分析', fontsize=16, pad=20, fontweight='bold')

    # 优化X轴标签显示
    plt.xticks(fontsize=12)

    # 调整图例位置，避免遮挡
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=12)
    ax.set_ylim(0, 115)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_dir = "ablation_evaluation_results/plots"
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "ablation_ranking_score.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 消融得分堆叠图已生成：{save_path}")


if __name__ == "__main__":
    calculate_ablation_scores_and_rank()