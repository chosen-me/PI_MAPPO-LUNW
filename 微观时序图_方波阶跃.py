import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import traci

from cacc_real_time_env import CACCRealTimeEnv
from mappo import MAPPO
from pi_mappo import PI_MAPPO
from baseline_agents import DQN_Agent, DDPG_Agent, Traditional_CACC, MPC_CACC

# ==========================================
# 全局学术级图表格式设置
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})

def run_independent_square_six_models():
    print("🚀 启动六模型：极端方波阶跃专项验证")

    out_dir = "evaluation_results/plots/微观时序图_方波阶跃"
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

    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    # 【修复点 1】：加入 'lead_a' 存储空间
    all_data = {algo: {'time': [], 'lead_v': [], 'lead_a': [], 'follow_v': [], 'spacing': [], 'accel': [], 'ttc': []} for algo in algorithms}

    for algo in algorithms:
        print(f"  ▶ 正在运行极端方波测试: {algo}")
        states = env.reset()
        env.disturbance_enabled = False

        agent = agents[algo]
        done, step = False, 0

        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            # 【暴力方波注入】
            if time_s < 10.0:
                target_accel = 1.5
            else:
                if ((step - 100) // 50) % 2 == 0:
                    target_accel = 2.0
                else:
                    target_accel = -2.0

            traci.vehicle.setSpeedMode(env.leader_id, 0)
            traci.vehicle.setAcceleration(env.leader_id, target_accel, env.simulation_step)

            if hasattr(agent, 'select_action'):
                actions = agent.select_action(states, exploration=False)
            else:
                actions = agent.get_actions(states, exploration=False)

            try:
                lead_v = traci.vehicle.getSpeed(env.leader_id)
            except:
                lead_v = 20.0

            follow_v, follow_a, spacing, rel_speed = states[0][0], states[0][1], states[0][2], states[0][3]
            ttc = spacing / abs(rel_speed) if rel_speed < -0.1 else 20.0

            all_data[algo]['time'].append(time_s)
            all_data[algo]['lead_v'].append(lead_v)
            # 【修复点 2】：把当前帧的指令加速度存起来
            all_data[algo]['lead_a'].append(target_accel)
            all_data[algo]['follow_v'].append(follow_v)
            all_data[algo]['spacing'].append(spacing)
            all_data[algo]['accel'].append(follow_a)
            all_data[algo]['ttc'].append(ttc)

            states, _, done, _ = env.step(actions)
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
            return 2.0, 0.8, 4
        else:
            return 1.5, 0.6, 2

    def plot_metric(metric, ylabel, title, yhline=None, ylim=None, fname="", legend_loc='best', bbox_to_anchor=None):
        plt.figure(figsize=fig_size)

        if yhline:
            plt.axhline(yhline[0], color=yhline[1], linestyle=yhline[2], linewidth=yhline[3], label=yhline[4],
                        zorder=10)

        # 【修复点 3】：增加对 lead_a 的判别与绘制，并适配图例列数
        if metric == 'lead_v':
            plt.plot(all_data['Traditional_CACC']['time'], all_data['Traditional_CACC']['lead_v'], 'k--', lw=3.5,
                     label='领头车极端方波', zorder=10)
            metric_key = 'follow_v'
        elif metric == 'lead_a':
            plt.plot(all_data['Traditional_CACC']['time'], all_data['Traditional_CACC']['lead_a'], 'k--', lw=3.5,
                     label='领头车方波指令', zorder=10)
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
        plt.xlim(0, 40)
        if ylim: plt.ylim(ylim)
        plt.grid(True, linestyle='--', alpha=0.6)

        # 动态控制图例列数：如果画了领头车（7条线），分4列好看些；否则分3列
        num_cols = 4 if metric in ['lead_v', 'lead_a'] else 3

        if bbox_to_anchor:
            plt.legend(loc=legend_loc, bbox_to_anchor=bbox_to_anchor, ncol=num_cols, fontsize=11, framealpha=0.9)
        else:
            plt.legend(loc=legend_loc, ncol=num_cols, fontsize=11, framealpha=0.9)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=400)
        plt.close()

    # 1. 速度图：右下角
    plot_metric('lead_v', '速度 (m/s)', '六模型对比：极端方波阶跃工况下的瞬态响应', legend_loc='lower right',
                fname="1_square_speed.png")

    # 2. 间距图：右上角（避开 15m 目标线）
    plot_metric('spacing', '车间距 (m)', '六模型对比：急刹/急起工况下的间距抗激波能力',
                yhline=(15.0, 'k', ':', 3.0, '期望间距(15m)'), legend_loc='upper right', fname="2_square_spacing.png")

    # 3. 加速度图：【修复点 4】改为传递 'lead_a' 触发黑虚线绘制
    plot_metric('lead_a', '加速度 (m/s²)', '六模型对比：应对极端的加速度指令解析', ylim=(-3.5, 3.5),
                legend_loc='lower right', fname="3_square_accel.png")

    # 4. TTC图：保留你自定义的悬浮位置
    plot_metric('ttc', 'TTC (s)', '六模型对比：防追尾绝对安全边界压测',
                yhline=(2.5, '#E74C3C', '--', 2.5, '安全红线(2.5s)'), ylim=(0, 22), legend_loc='center right',
                bbox_to_anchor=(1.0, 0.30), fname="4_square_ttc.png")

    print(f"\n✅ 4 张独立的【极端方波】精准排版对比图（含加速度黑虚线）已生成至：{out_dir}")

if __name__ == "__main__":
    run_independent_square_six_models()