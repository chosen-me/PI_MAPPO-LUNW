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


def run_string_stability_random():
    print("🚀 启动串稳定性专项验证：不可预见性随机扰动 (Chaos Traffic)...")

    out_dir = "evaluation_results/plots/随机扰动串稳定性分析"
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
        'PI-MAPPO': 'models/best_pimappo.pth'
    }

    for algo_name, path in model_paths.items():
        if os.path.exists(path):
            agents[algo_name].load_models(path)

    # 随机扰动下跑久一点（50秒），充分展现波的传递与衰减过程
    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 500}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    colors = {'Leader': 'k', 'F1': '#e74c3c', 'F3': '#f39c12', 'F5': '#3498db'}

    for algo in algorithms:
        print(f"  ▶ 正在运行随机扰动串稳定性测试: {algo}")
        # 【修复点 1】：在数据字典中加入 lead_a
        data = {'time': [], 'lead_v': [], 'lead_a': [], 'v1': [], 'a1': [], 'v3': [], 'a3': [], 'v5': [], 'a5': []}

        # 为了保证可重复性比对，强制固定随机种子
        np.random.seed(42)
        import random
        random.seed(42)

        states = env.reset()
        # 开启环境内置的真实人类司机随机扰动模块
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

            # 【修复点 2】：通过 TraCI 实时获取领头车的真实物理加速度
            try:
                lead_a = traci.vehicle.getAcceleration(env.leader_id)
            except:
                lead_a = 0.0

            data['time'].append(time_s)
            data['lead_v'].append(info['leader_speed'])
            data['lead_a'].append(lead_a)

            data['v1'].append(states[0][0]);
            data['a1'].append(states[0][1])
            data['v3'].append(states[2][0]);
            data['a3'].append(states[2][1])
            data['v5'].append(states[4][0]);
            data['a5'].append(states[4][1])

            step += 1

        # 绘图
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        # 图1：速度
        axes[0].plot(data['time'], data['lead_v'], '--', color=colors['Leader'], linewidth=3.0,
                     label='领头车 (随机扰动)')
        axes[0].plot(data['time'], data['v1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[0].plot(data['time'], data['v3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[0].plot(data['time'], data['v5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (F5)')
        axes[0].set_ylabel('速度 (m/s)', fontsize=14, fontweight='bold')
        axes[0].set_title(f'[{algo}] 动态鲁棒串稳定性：随机多工况突变速度传递', fontsize=16, fontweight='bold', pad=10)
        axes[0].legend(loc='lower right', ncol=4, fontsize=12)

        # 图2：加速度
        # 【修复点 3】：将领头车加速度黑虚线画到图上
        axes[1].plot(data['time'], data['lead_a'], '--', color=colors['Leader'], linewidth=3.0,
                     label='领头车真实加速度')
        axes[1].plot(data['time'], data['a1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[1].plot(data['time'], data['a3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[1].plot(data['time'], data['a5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (F5)')
        axes[1].set_ylabel('加速度 (m/s²)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('仿真时间 (s)', fontsize=14, fontweight='bold')
        axes[1].set_title(f'[{algo}] 动态鲁棒串稳定性：随机混沌环境中的抗激波能力', fontsize=16, fontweight='bold',
                          pad=10)
        # 将列数调整为 4，适配新加的图例
        axes[1].legend(loc='upper right', ncol=4, fontsize=12)

        for ax in axes:
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_xlim(0, 50)

        plt.tight_layout()
        safe_algo_name = algo.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(out_dir, f"string_stability_random_{safe_algo_name}.png"), dpi=400,
                    bbox_inches='tight')
        plt.close(fig)

    env.close()
    print("\n🎉 所有随机扰动串稳定性图表已生成完毕！")


if __name__ == "__main__":
    run_string_stability_random()