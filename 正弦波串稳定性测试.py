import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import traci

from cacc_real_time_env import CACCRealTimeEnv
from mappo import MAPPO
from pi_mappo import PI_MAPPO
from baseline_agents import DQN_Agent, DDPG_Agent, Traditional_CACC, MPC_CACC

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def run_string_stability_sine():
    print("🚀 启动串稳定性专项验证：连续平滑交通流 (正弦波)...")

    out_dir = "evaluation_results/plots/正弦波串稳定性分析"
    os.makedirs(out_dir, exist_ok=True)

    num_followers = 5
    algorithms = ['Traditional_CACC', 'MPC_CACC', 'DQN', 'DDPG', 'MAPPO',
                  'PI-MAPPO']

    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(num_agents=num_followers),
        'DQN': DQN_Agent(num_followers, 9),
        'DDPG': DDPG_Agent(num_followers, 9),
        'MAPPO': MAPPO(num_followers, 9, 1),
        'PI-MAPPO': PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True)
    }

    model_paths = {
        'DQN': 'models/best_dqn.pth', 'DDPG': 'models/best_ddpg.pth', 'MAPPO': 'models/best_mappo.pth',
        'PI-MAPPO': 'models/best_pimappo.pth',
    }

    for algo_name, path in model_paths.items():
        if os.path.exists(path):
            agents[algo_name].load_models(path)

    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    colors = {'Leader': 'k', 'F1': '#e74c3c', 'F3': '#f39c12', 'F5': '#3498db'}

    for algo in algorithms:
        print(f"  ▶ 正在运行正弦波串稳定性测试: {algo}")
        data = {'time': [], 'lead_v': [], 'lead_a': [], 'v1': [], 'a1': [], 'v3': [], 'a3': [], 'v5': [], 'a5': []}
        states = env.reset()
        env.disturbance_enabled = False

        agent = agents[algo]
        done, step = False, 0

        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            # 【修复版扰动注入】：保证速度与加速度的绝对平滑连续
            if time_s < 10.0:
                # 预热期：将恒定加速度精准对齐到正弦波的初始导数 1.5708
                target_accel = 5.0 * (2 * np.pi / 20.0)
                traci.vehicle.setSpeedMode(env.leader_id, 0)
                traci.vehicle.setAcceleration(env.leader_id, target_accel, env.simulation_step)
            else:
                # 10秒后：直接使用解析求导后的余弦波作为加速度指令，避免差分求导带来的零点坍塌
                t_sine = time_s - 10.0
                des_a = 5.0 * (2 * np.pi / 20.0) * np.cos(2 * np.pi * t_sine / 20.0)

                traci.vehicle.setSpeedMode(env.leader_id, 0)
                traci.vehicle.setAcceleration(env.leader_id, des_a, env.simulation_step)

            if hasattr(agent, 'select_action'):
                actions = agent.select_action(states, exploration=False)
            else:
                actions = agent.get_actions(states, exploration=False)

            try:
                lead_v = traci.vehicle.getSpeed(env.leader_id)
            except:
                lead_v = 20.0

            data['time'].append(time_s)
            data['lead_v'].append(lead_v)
            data['lead_a'].append(des_a if time_s >= 10.0 else target_accel)

            data['v1'].append(states[0][0]);
            data['a1'].append(states[0][1])
            data['v3'].append(states[2][0]);
            data['a3'].append(states[2][1])
            data['v5'].append(states[4][0]);
            data['a5'].append(states[4][1])

            states, _, done, _ = env.step(actions)
            step += 1

        # 绘图
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        axes[0].plot(data['time'], data['lead_v'], '--', color=colors['Leader'], linewidth=3.0, label='领头车 (Leader)')
        axes[0].plot(data['time'], data['v1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[0].plot(data['time'], data['v3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[0].plot(data['time'], data['v5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (F5)')
        axes[0].set_ylabel('速度 (m/s)', fontsize=14, fontweight='bold')
        axes[0].set_title(f'[{algo}] 稳态串稳定性：连续交通流速度波衰减分析', fontsize=16, fontweight='bold', pad=10)
        axes[0].legend(loc='lower right', ncol=4, fontsize=12)

        axes[1].plot(data['time'], data['lead_a'], '--', color=colors['Leader'], linewidth=3.0,
                     label='领头车加速度指令')
        axes[1].plot(data['time'], data['a1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[1].plot(data['time'], data['a3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[1].plot(data['time'], data['a5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (F5)')
        axes[1].set_ylabel('加速度 (m/s²)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('仿真时间 (s)', fontsize=14, fontweight='bold')
        axes[1].set_title(f'[{algo}] 稳态串稳定性：加速度谐波在车队中的传播', fontsize=16, fontweight='bold', pad=10)
        axes[1].legend(loc='upper right', ncol=4, fontsize=12)

        for ax in axes:
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_xlim(0, 40)

        plt.tight_layout()
        safe_algo_name = algo.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(out_dir, f"string_stability_sine_{safe_algo_name}.png"), dpi=400, bbox_inches='tight')
        plt.close(fig)

    env.close()
    print("\n🎉 所有正弦波串稳定性图表已生成完毕！")


if __name__ == "__main__":
    run_string_stability_sine()