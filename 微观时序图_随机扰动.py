import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import traci
import random

from cacc_real_time_env import CACCRealTimeEnv
from mappo import MAPPO
from pi_mappo import PI_MAPPO
from baseline_agents import DQN_Agent, DDPG_Agent, Traditional_CACC, MPC_CACC

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def run_independent_random_six_models():
    print("🚀 启动六模型：随机混沌扰动终极排版验证（含领头车加速度）...")

    out_dir = "evaluation_results/plots/微观时序图_随机扰动"
    os.makedirs(out_dir, exist_ok=True)

    algorithms = ['Traditional_CACC', 'MPC_CACC', 'DQN', 'DDPG', 'MAPPO', 'PI-MAPPO']
    num_followers = 5

    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(num_agents=num_followers),
        'DQN': DQN_Agent(num_followers, 9),
        'DDPG': DDPG_Agent(num_followers, 9),
        'MAPPO': MAPPO(num_followers, 9, 1),
        'PI-MAPPO': PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True)
    }

    model_paths = {
        'DQN': 'models/best_dqn.pth', 'DDPG': 'models/best_ddpg.pth',
        'MAPPO': 'models/best_mappo.pth', 'PI-MAPPO': 'models/best_pimappo.pth'
    }

    for algo_name, path in model_paths.items():
        if os.path.exists(path): agents[algo_name].load_models(path)

    # 随机测试跑 50 秒
    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 500}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    all_data = {algo: {'time': [], 'lead_v': [], 'lead_a': [], 'follow_v': [], 'spacing': [], 'accel': [], 'ttc': []}
                for algo in algorithms}

    for algo in algorithms:
        print(f"  ▶ 正在运行随机流测试: {algo}")
        # 固定随机种子
        np.random.seed(42)
        random.seed(42)

        states = env.reset()
        env.disturbance_enabled = True

        agent = agents[algo]
        done, step = False, 0

        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            if hasattr(agent, 'select_action'):
                actions = agent.select_action(states, exploration=False)
            else:
                actions = agent.get_actions(states, exploration=False)

            states, _, done, info = env.step(actions)

            # 【核心功能】：抓取领头车真实加速度
            try:
                lead_a = traci.vehicle.getAcceleration(env.leader_id)
            except:
                lead_a = 0.0

            follow_v, follow_a, spacing, rel_speed = states[0][0], states[0][1], states[0][2], states[0][3]
            ttc = spacing / abs(rel_speed) if rel_speed < -0.1 else 20.0

            all_data[algo]['time'].append(time_s)
            all_data[algo]['lead_v'].append(info['leader_speed'])
            all_data[algo]['lead_a'].append(lead_a)
            all_data[algo]['follow_v'].append(follow_v)
            all_data[algo]['spacing'].append(spacing)
            all_data[algo]['accel'].append(follow_a)
            all_data[algo]['ttc'].append(ttc)

            step += 1

    env.close()

    # ================= 绘图部分 =================
    colors = {
        'Traditional_CACC': '#A0AAB2', 'MPC_CACC': '#F39C12', 'DQN': '#FFB7B2',
        'DDPG': '#1982C4', 'MAPPO': '#8AC926', 'PI-MAPPO': '#E74C3C'
    }
    fig_size = (12, 5.5)

    def set_style(algo_name):
        if 'PI-MAPPO' in algo_name:
            return 2.5, 0.95, 5
        elif 'MPC' in algo_name:
            return 2.0, 0.85, 4
        else:
            return 2.0, 0.85, 2

    def plot_metric(metric, ylabel, title, yhline=None, ylim=None, fname="", legend_loc='best', bbox_to_anchor=None):
        plt.figure(figsize=fig_size)
        if yhline:
            plt.axhline(yhline[0], color=yhline[1], linestyle=yhline[2], linewidth=yhline[3], label=yhline[4],
                        zorder=10)

        # 专门处理速度和加速度两张图的领头车黑虚线逻辑
        if metric == 'lead_v':
            plt.plot(all_data['Traditional_CACC']['time'], all_data['Traditional_CACC']['lead_v'], 'k--', lw=3.0,
                     label='领头车随机速度', zorder=10)
            metric_key = 'follow_v'
        elif metric == 'lead_a':
            plt.plot(all_data['Traditional_CACC']['time'], all_data['Traditional_CACC']['lead_a'], 'k--', lw=3.0,
                     label='领头车真实加速度', zorder=10)
            metric_key = 'accel'
        else:
            metric_key = metric

        for algo in algorithms:
            lw, alpha, z_order = set_style(algo)
            plt.plot(all_data[algo]['time'], all_data[algo][metric_key], color=colors[algo], lw=lw, alpha=alpha,
                     label=algo, zorder=z_order)

        plt.ylabel(ylabel, fontsize=14, fontweight='bold')
        plt.xlabel('仿真时间 (s)', fontsize=14, fontweight='bold')
        plt.title(title, fontsize=16, fontweight='bold', pad=15)
        plt.xlim(0, 50)  # 注意：随机扰动是 50 秒
        if ylim: plt.ylim(ylim)
        plt.grid(True, linestyle='--', alpha=0.6)

        if bbox_to_anchor:
            plt.legend(loc=legend_loc, bbox_to_anchor=bbox_to_anchor, ncol=4 if metric == 'lead_a' else 3, fontsize=11,
                       framealpha=0.9)
        else:
            plt.legend(loc=legend_loc, ncol=4 if metric == 'lead_a' else 3, fontsize=11, framealpha=0.9)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=400)
        plt.close()

    plot_metric('lead_v', '速度 (m/s)', '六模型对比：混沌随机工况下的速度鲁棒性传递', legend_loc='lower right',
                fname="1_random_speed.png")
    plot_metric('spacing', '车间距 (m)', '六模型对比：混沌环境中的车队间距抗震荡分析',
                yhline=(15.0, 'k', ':', 3.0, '期望间距(15m)'), legend_loc='upper right', fname="2_random_spacing.png")
    # 传入 lead_a，绘制领头车加速度黑虚线
    plot_metric('lead_a', '加速度 (m/s²)', '六模型对比：不可预见突变下的极限抗激波能力', ylim=(-3.5, 3.5),
                legend_loc='lower right', fname="3_random_accel.png")
    # TTC：悬浮右侧居中
    plot_metric('ttc', 'TTC (s)', '六模型对比：随机突发态势下的动态安全红线压测',
                yhline=(2.5, '#E74C3C', '--', 2.5, '安全红线(2.5s)'), ylim=(0, 22), legend_loc='center right',
                bbox_to_anchor=(1.0, 0.25), fname="4_random_ttc.png")

    print(f"\n✅ 4 张独立的【随机混沌扰动】完美排版图已生成至：{out_dir}")


if __name__ == "__main__":
    run_independent_random_six_models()