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


def run_all_string_stability():
    print("🚀 启动模型串稳定性（String Stability）独立专项验证...")
    print("⏳ 注意：包含 MPC 算法在线求解，请耐心等待...")

    out_dir = "evaluation_results/plots/激波串稳定性分析"
    os.makedirs(out_dir, exist_ok=True)

    num_followers = 5

    # 1. 定义需要测试的算法
    algorithms = [
        'Traditional_CACC',
        'MPC_CACC',
        'DQN',
        'DDPG',
        'MAPPO',
        'PI-MAPPO'
    ]

    # 2. 实例化 8 个智能体
    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(num_agents=num_followers),
        'DQN': DQN_Agent(num_followers, 9),
        'DDPG': DDPG_Agent(num_followers, 9),
        'MAPPO': MAPPO(num_followers, 9, 1),
        'PI-MAPPO': PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True)
    }

    # 3. 映射并加载预训练权重
    model_paths = {
        'DQN': 'models/best_dqn.pth',
        'DDPG': 'models/best_ddpg.pth',
        'MAPPO': 'models/best_mappo.pth',
        'PI-MAPPO': 'models/best_pimappo.pth',
    }

    for algo_name, path in model_paths.items():
        if os.path.exists(path):
            agents[algo_name].load_models(path)
            print(f"🌟 成功加载模型: {algo_name}")
        else:
            print(f"⚠️ 未找到 {algo_name} 权重，将使用初始参数。")

    # 4. 初始化仿真环境
    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    # 固定的配色方案（领头车黑，F1红，F3橙，F5蓝）
    colors = {
        'Leader': 'k',
        'F1': '#e74c3c',
        'F3': '#f39c12',
        'F5': '#3498db'
    }

    # 5. 开始遍历 8 个算法进行独立测试和绘图
    for algo in algorithms:
        print(f"\n  ▶ 正在运行串稳定性测试并绘图: {algo}")

        # 为当前算法重置数据记录器
        data = {'time': [], 'lead_v': [], 'lead_a': [],
                'v1': [], 'a1': [], 'v3': [], 'a3': [], 'v5': [], 'a5': []}

        states = env.reset()
        env.disturbance_enabled = False

        agent = agents[algo]
        done = False
        step = 0

        # 执行仿真
        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            # 注入方波扰动 (最考验串稳定性的急刹急起)
            if time_s < 10.0:
                target_accel = 1.5  # 前10秒平滑起步
            else:
                # 10秒后，每 5 秒进行一次极端交替 (+2.0 和 -2.0)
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

            # 提取各个车辆的状态
            data['time'].append(time_s)
            data['lead_v'].append(lead_v)
            data['lead_a'].append(target_accel)

            data['v1'].append(states[0][0])
            data['a1'].append(states[0][1])
            data['v3'].append(states[2][0])
            data['a3'].append(states[2][1])
            data['v5'].append(states[4][0])
            data['a5'].append(states[4][1])

            states, _, done, _ = env.step(actions)
            step += 1

        # ==========================================
        # 当前算法的数据收集完毕，开始绘制独立的学术图表
        # ==========================================
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        # ---------------- 1. 速度波传递 ----------------
        axes[0].plot(data['time'], data['lead_v'], '--', color=colors['Leader'], linewidth=3.0, label='领头车 (Leader)')
        axes[0].plot(data['time'], data['v1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[0].plot(data['time'], data['v3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[0].plot(data['time'], data['v5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (队尾 F5)')

        axes[0].set_ylabel('速度 (m/s)', fontsize=14, fontweight='bold')
        axes[0].set_title(f'[{algo}] 串稳定性分析：速度扰动传播 (Speed Propagation)', fontsize=16, fontweight='bold',
                          pad=10)
        axes[0].legend(loc='lower right', ncol=4, fontsize=12)

        # ---------------- 2. 加速度波传递 ----------------
        axes[1].plot(data['time'], data['lead_a'], '--', color=colors['Leader'], linewidth=3.0, label='领头车方波指令')
        axes[1].plot(data['time'], data['a1'], color=colors['F1'], linewidth=2.5, alpha=0.9, label='跟随车 1 (F1)')
        axes[1].plot(data['time'], data['a3'], color=colors['F3'], linewidth=2.5, alpha=0.8, label='跟随车 3 (F3)')
        axes[1].plot(data['time'], data['a5'], color=colors['F5'], linewidth=2.5, alpha=0.8, label='跟随车 5 (队尾 F5)')

        axes[1].set_ylabel('加速度 (m/s²)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('仿真时间 (s)', fontsize=14, fontweight='bold')
        axes[1].set_title(f'[{algo}] 串稳定性分析：高频阶跃工况传播 (Accel Propagation)', fontsize=16, fontweight='bold',
                          pad=10)
        axes[1].legend(loc='upper right', ncol=4, fontsize=12)

        for ax in axes:
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.set_xlim(0, 40)

        plt.tight_layout()

        # 安全的文件名处理
        safe_algo_name = algo.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        save_path = os.path.join(out_dir, f"string_stability_{safe_algo_name}.png")
        plt.savefig(save_path, dpi=400, bbox_inches='tight')
        plt.close(fig)  # 绘制完一张图后关闭，释放内存

        print(f"    ✅ 已生成图表：{save_path}")

    env.close()
    print("\n🎉 所有 8 个模型的串稳定性图表已全部生成完毕！")


if __name__ == "__main__":
    run_all_string_stability()