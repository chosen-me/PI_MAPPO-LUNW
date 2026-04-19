import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from math import pi
import torch
from torch.distributions import Normal

# 导入你的环境和算法
from cacc_real_time_env import CACCRealTimeEnv
from pi_mappo import PI_MAPPO

# 设置中文字体与全局绘图样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


# ==========================================
# 1. 定义消融实验专用智能体
# ==========================================
class Ablation_PI_MAPPO(PI_MAPPO):
    def __init__(self, num_agents, state_dim, action_dim, config=None, use_aeb=True, use_asym=True):
        """
        继承 PI_MAPPO，并在动作选择底层植入模块消融开关
        """
        super().__init__(num_agents, state_dim, action_dim, config)
        self.use_aeb = use_aeb
        self.use_asym = use_asym
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def select_action(self, states, exploration=False):
        """重写动作选择逻辑，加入消融开关控制"""
        with torch.no_grad():
            states_tensor = torch.FloatTensor(np.array(states)).to(self.device) / self.state_scale
            agent_ids = torch.arange(self.num_agents, device=self.device)

            action_mean, action_std = self.actor(states_tensor, agent_ids)
            dist = Normal(action_mean, action_std)
            action_nn = dist.sample() if exploration else action_mean

        action_nn_np = torch.clamp(action_nn, -1.0, 1.0).cpu().numpy()

        final_actions = []
        for i in range(self.num_agents):
            spacing = states[i][2]
            rel_speed = states[i][3]

            # 计算物理先验与网络残差
            prior_a = self.get_prior_action(states[i])
            nn_a = self.residual_scale * action_nn_np[i][0]

            # 2. 【消融控制点 A】：非对称残差约束
            if self.use_asym:
                # 保持这种温和的约束：只有在物理常识判断需要较强力度刹车（<-1.5m/s²）时，
                # 才切断神经网络的加速试探。这给予了网络充分的微调空间。
                if prior_a < -0.5 and nn_a > 0.0:
                    nn_a = 0.0

            final_a = prior_a + nn_a

            # 3. 【消融控制点 B】：动态 AEB 安全护盾
            if self.use_aeb:
                ttc = spacing / abs(rel_speed) if rel_speed < -0.1 else 999.0

                # 【微调核心】：将 TTC 的触发阈值从 1.5s 提升至 2.0s。
                # 1.5s 在物理层面上过于极限，遇到系统离散步长的延迟极易发生轻微追尾。
                # 2.0s 能够在不破坏神经网络平顺性的前提下，留出绝对安全的刹车缓冲期。
                if spacing < 5.0 or (spacing < 15.0 and ttc < 2.0):
                    final_a = -1.0

            final_actions.append([np.clip(final_a, -1.0, 1.0)])

        return final_actions

# ==========================================
# 2. 消融实验全方位评估器
# ==========================================
class AblationEvaluator:
    def __init__(self, episodes_per_scenario=100):
        self.episodes_per_scenario = episodes_per_scenario
        self.scenarios = ['straight', 'curve_left', 'curve_right']

        self.algorithms = ['PI-MAPPO (完整版)', 'PI-MAPPO (w/o AEB)', 'PI-MAPPO (w/o Asym)']

        # 独立的数据输出文件夹，避免覆盖原有评估数据
        self.out_dir = "ablation_evaluation_results"
        self.data_dir = os.path.join(self.out_dir, "data")
        self.plot_dir = os.path.join(self.out_dir, "plots")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

        num_followers = 5

        # 实例化消融智能体
        self.agents = {
            'PI-MAPPO (完整版)': Ablation_PI_MAPPO(num_followers, 9, 1, use_aeb=True, use_asym=True),
            'PI-MAPPO (w/o AEB)': Ablation_PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True),
            'PI-MAPPO (w/o Asym)': Ablation_PI_MAPPO(num_followers, 9, 1, use_aeb=True, use_asym=False)
        }

        # 加载对应的训练权重
        model_paths = {
            'PI-MAPPO (完整版)': 'models/best_pimappo.pth',  # 若之前保存的名字不同请相应修改
            'PI-MAPPO (w/o AEB)': 'models/best_pimappo.pth',
            'PI-MAPPO (w/o Asym)': 'models/best_pimappo_no_asym.pth'
        }

        for algo_name, path in model_paths.items():
            if os.path.exists(path):
                self.agents[algo_name].load_models(path)
                print(f"🌟 成功加载消融模型权重: {algo_name}")
            else:
                print(f"⚠️ 警告: 未找到 {algo_name} 的权重文件 {path}，将使用随机参数运行。")

        self.all_metrics_records = []

    def run_evaluation(self):
        """执行消融评估并收集环境原生数据"""
        for scenario in self.scenarios:
            print(f"\n" + "=" * 50)
            print(f"🚗 开始消融评估场景: {scenario.upper()}")
            print("=" * 50)

            env_config = {
                'scenario_type': scenario,
                'gui': False,
                'max_steps_per_episode': 500
            }
            # 设定跟随车为5辆
            env = CACCRealTimeEnv(env_config, num_followers=5)

            for algo_name in self.algorithms:
                print(f"  ▶ 正在验证消融组: {algo_name}")
                agent = self.agents[algo_name]

                for ep in tqdm(range(self.episodes_per_scenario), leave=False, desc=f"{algo_name} 测试中"):
                    states = env.reset()
                    done = False
                    step = 0

                    while not done and step < env_config['max_steps_per_episode']:
                        actions = agent.select_action(states, exploration=False)
                        states, _, done, _ = env.step(actions)
                        step += 1

                    metrics = env.get_performance_metrics()
                    if not metrics:
                        continue

                    record = {
                        'Scenario': scenario,
                        'Algorithm': algo_name,
                        'Episode': ep,
                        'Collision_Count': metrics['collision_count'],
                        'Avg_Speed': np.mean(metrics['avg_speed']),
                        'Speed_Error': np.mean(metrics['speed_following_error']),
                        'Min_Spacing': np.min(metrics['min_spacing']),
                        'Spacing_Error': np.mean(metrics['spacing_error']),
                        'Spacing_Std': np.mean(metrics['spacing_std']),
                        'TTC_Below_3s_Pct': np.mean(metrics['ttc_below_3_percent']),
                        'Accel_RMS': np.mean(metrics['accel_rms']),
                        'Avg_Jerk': np.mean(metrics['avg_jerk'])
                    }
                    self.all_metrics_records.append(record)

                    if ep == 0:
                        save_path = os.path.join(self.data_dir, f"{scenario}_{algo_name.replace('/', '_')}_ep{ep}.npz")
                        env.save_episode_data(filename=save_path)

            env.close()

        # 数据汇总落盘
        self.df_metrics = pd.DataFrame(self.all_metrics_records)
        csv_path = os.path.join(self.data_dir, "ablation_metrics_report.csv")
        self.df_metrics.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\n💾 消融量化指标已保存至: {csv_path}")

        self.generate_paper_charts()

    # ==========================================
    # 消融制图系统
    # ==========================================
    def generate_paper_charts(self):
        print("📊 正在生成消融实验高级图表...")
        self._plot_collision_bar()
        self._plot_boxplots()
        self._plot_radar_charts()
        self._plot_detail_timelines()
        print(f"✅ 所有消融图表已生成至 {self.plot_dir}/ 目录")

    def _plot_collision_bar(self):
        """生成碰撞次数柱状图：直观展示AEB模块的核心价值"""
        plt.figure(figsize=(10, 6))
        # 对所有场景、所有回合的碰撞次数求和
        collision_summary = self.df_metrics.groupby('Algorithm')['Collision_Count'].sum().reset_index()

        sns.barplot(data=collision_summary, x='Algorithm', y='Collision_Count',
                    palette=['#9b59b6', '#e74c3c', '#f39c12'])
        plt.title('消融实验：多场景累积碰撞次数对比 (安全性核心验证)', fontsize=16, pad=15)
        plt.ylabel('累积物理碰撞总次数', fontsize=14)
        plt.xlabel('消融实验组', fontsize=14)
        plt.xticks(fontsize=12)

        # 在柱子上标出具体数值
        for index, row in collision_summary.iterrows():
            plt.text(index, row.Collision_Count + max(0.1, row.Collision_Count * 0.02),
                     int(row.Collision_Count), color='black', ha="center", fontsize=13, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_dir, "ablation_collisions.png"), dpi=300)
        plt.close()

    def _plot_boxplots(self):
        """生成箱线图：展示不同约束条件下的误差分布"""
        metrics_to_plot = {
            'Spacing_Error': '平均间距跟踪误差 (m)\n↓ 越小越好 (衡量稳定性)',
            'TTC_Below_3s_Pct': 'TTC < 3s 危险时间占比 (%)\n↓ 越小越好 (衡量安全性)'
        }

        for metric, ylabel in metrics_to_plot.items():
            plt.figure(figsize=(12, 6))
            sns.boxplot(data=self.df_metrics, x='Scenario', y=metric, hue='Algorithm',
                        palette=['#9b59b6', '#e74c3c', '#f39c12'], showfliers=False, width=0.6)

            plt.title(f'模块消融性能对比 - {metric.replace("_", " ")}', fontsize=16, pad=15)
            plt.xlabel('测试场景 (直道 / 左弯 / 右弯)', fontsize=14)
            plt.ylabel(ylabel, fontsize=14)
            plt.legend(title='消融组', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()

            plt.savefig(os.path.join(self.plot_dir, f"ablation_boxplot_{metric}.png"), dpi=300)
            plt.close()

    def _plot_radar_charts(self):
        labels = np.array(['安全性 (1/TTC风险)', '效率性 (速度误差倒数)', '舒适性 (1/Jerk)', '稳定性 (1/间距方差)'])
        num_vars = len(labels)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]

        df_mean = self.df_metrics.groupby(['Scenario', 'Algorithm']).mean(numeric_only=True).reset_index()

        for scenario in self.scenarios:
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
            df_scenario = df_mean[df_mean['Scenario'] == scenario]

            colors = {'PI-MAPPO (完整版)': '#9b59b6', 'PI-MAPPO (w/o AEB)': '#e74c3c', 'PI-MAPPO (w/o Asym)': '#f39c12'}

            for _, row in df_scenario.iterrows():
                safety = max(0, 100 - row['TTC_Below_3s_Pct'] * 2 - row['Collision_Count'] * 20)
                efficiency = max(0, 100 - row['Speed_Error'] * 15)
                comfort = max(0, 100 - row['Avg_Jerk'] * 30)
                stability = max(0, 100 - row['Spacing_Std'] * 20)

                values = [safety, efficiency, comfort, stability]
                values += values[:1]

                algo = row['Algorithm']
                color = colors.get(algo, '#333333')

                ax.plot(angles, values, linewidth=2.5, label=algo, color=color)
                ax.fill(angles, values, alpha=0.15, color=color)

            ax.set_theta_offset(pi / 2)
            ax.set_theta_direction(-1)
            ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=12)
            ax.set_ylim(0, 100)
            plt.title(f'消融实验综合性能雷达图 - {scenario.upper()}', size=16, y=1.1)
            plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

            plt.savefig(os.path.join(self.plot_dir, f"ablation_radar_{scenario}.png"), dpi=300, bbox_inches='tight')
            plt.close()

    def _plot_detail_timelines(self):
        scenario = 'straight'
        colors = {'PI-MAPPO (完整版)': '#9b59b6', 'PI-MAPPO (w/o AEB)': '#e74c3c', 'PI-MAPPO (w/o Asym)': '#f39c12'}

        fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

        for algo in self.algorithms:
            file_name = f"{scenario}_{algo.replace('/', '_')}_ep0.npz"
            file_path = os.path.join(self.data_dir, file_name)
            if not os.path.exists(file_path):
                continue

            data = np.load(file_path, allow_pickle=True)
            time = data['time']
            speed = data['states'][:, 0, 0]
            spacing = data['states'][:, 0, 2]

            ttc = []
            for state in data['states']:
                rel_v = state[0, 3]
                space = state[0, 2]
                val = space / abs(rel_v) if rel_v < -0.1 else 20.0
                ttc.append(min(20.0, val))

            lw = 2.5 if algo == 'PI-MAPPO (完整版)' else 1.8
            alpha = 1.0 if algo == 'PI-MAPPO (完整版)' else 0.8
            min_len = min(len(time), len(speed), len(spacing), len(ttc))

            axes[0].plot(time[:min_len], speed[:min_len], label=algo, color=colors[algo], linewidth=lw, alpha=alpha)
            axes[1].plot(time[:min_len], spacing[:min_len], label=algo, color=colors[algo], linewidth=lw, alpha=alpha)
            axes[2].plot(time[:min_len], ttc[:min_len], label=algo, color=colors[algo], linewidth=lw, alpha=alpha)

        try:
            lead_v = data['leader_speeds']
            axes[0].plot(time[:len(lead_v)], lead_v, 'k--', linewidth=2, label='领头车(Leader)')
        except:
            pass

        axes[0].set_ylabel('速度 (m/s)', fontsize=12)
        axes[0].set_title('各消融模型：速度跟踪对比', fontsize=14)
        axes[0].legend(loc='lower right', ncol=2)

        axes[1].axhline(y=15.0, color='k', linestyle=':', label='期望间距 15m')
        axes[1].set_ylabel('间距 (m)', fontsize=12)
        axes[1].set_title('各消融模型：车间距保持能力 (关注缺失约束时的距离偏离)', fontsize=14)
        axes[1].legend(loc='upper right')

        axes[2].axhline(y=3.0, color='r', linestyle='--', linewidth=2, label='安全临界线 (3s)')
        axes[2].set_ylabel('TTC (s)', fontsize=12)
        axes[2].set_ylim(0, 15)
        axes[2].set_xlabel('仿真时间 (s)', fontsize=12)
        axes[2].set_title('各消融模型：安全碰撞时间余量 (缺失AEB时的危险下探)', fontsize=14)
        axes[2].legend(loc='upper right')

        for ax in axes:
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_dir, "ablation_timeline_details.png"), dpi=600)
        plt.close()


if __name__ == "__main__":
    print("🚀 启动 CACC 消融核心机制评估系统...")
    evaluator = AblationEvaluator(episodes_per_scenario=100)
    evaluator.run_evaluation()