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


def run_perfect_tracking_eight_models():
    print("🚀 启动常规连续车流（正弦扰动）八模型终极跟踪专项验证...")
    print("⏳ 注意：由于包含了 MPC 算法 (需进行在线滚动优化求解)，该脚本运行时间可能稍长，请耐心等待...")

    out_dir = "evaluation_results_off/plots"
    os.makedirs(out_dir, exist_ok=True)

    # 包含全部 8 个模型的终极大名单
    algorithms = [
        'Traditional_CACC',
        'MPC_CACC',
        'DQN',
        'DDPG',
        'MAPPO',
        'PI-MAPPO (w/o Asym)',
        'PI-MAPPO (完整版)',
        'PI-MAPPO (w/o AEB)'
    ]

    num_followers = 5

    # 实例化 8 个智能体
    agents = {
        'Traditional_CACC': Traditional_CACC(),
        'MPC_CACC': MPC_CACC(num_agents=num_followers),
        'DQN': DQN_Agent(num_followers, 9),
        'DDPG': DDPG_Agent(num_followers, 9),
        'MAPPO': MAPPO(num_followers, 9, 1),
        'PI-MAPPO (w/o Asym)': PI_MAPPO(num_followers, 9, 1, use_aeb=True, use_asym=False),
        'PI-MAPPO (完整版)': PI_MAPPO(num_followers, 9, 1, use_aeb=True, use_asym=True),
        'PI-MAPPO (w/o AEB)': PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True)
    }

    # 对应的权重文件路径映射
    model_paths = {
        'DQN': 'models/best_dqn.pth',
        'DDPG': 'models/best_ddpg.pth',
        'MAPPO': 'models/best_mappo.pth',
        'PI-MAPPO (完整版)': 'models/best_pimappo.pth',
        'PI-MAPPO (w/o AEB)': 'models/best_pimappo.pth',
        'PI-MAPPO (w/o Asym)': 'models/best_pimappo_no_asym.pth'
    }

    # 加载 RL 模型权重 (传统算法和 MPC 不需要加载权重)
    for algo_name, path in model_paths.items():
        if os.path.exists(path):
            agents[algo_name].load_models(path)
            print(f"🌟 成功加载权重: {algo_name}")
        else:
            print(f"⚠️ 未找到 {algo_name} 权重文件，使用初始参数。")

    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 400}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    all_data = {algo: {'time': [], 'lead_v': [], 'follow_v': [], 'spacing': []} for algo in algorithms}

    for algo in algorithms:
        print(f"  ▶ 正在运行平滑跟随测试: {algo}")
        states = env.reset()

        # 强制关闭环境自带的随机扰动
        env.disturbance_enabled = False

        agent = agents[algo]
        done = False
        step = 0

        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            # 【符合物理规律的扰动注入】
            if time_s < 10.0:
                # 前 10 秒平滑起步，1.5m/s² 加速到 20m/s
                target_accel = 1.5
                traci.vehicle.setSpeedMode(env.leader_id, 0)
                traci.vehicle.setAcceleration(env.leader_id, target_accel, env.simulation_step)
            else:
                # 10 秒后进入正弦波平滑起伏车流
                target_speed = 20.0 + 5.0 * np.sin(2 * np.pi * (time_s - 10.0) / 20.0)
                curr_v = traci.vehicle.getSpeed(env.leader_id)
                des_a = (target_speed - curr_v) / env.simulation_step
                des_a = np.clip(des_a, -3.0, 3.0)

                traci.vehicle.setSpeedMode(env.leader_id, 0)
                traci.vehicle.setAcceleration(env.leader_id, des_a, env.simulation_step)

            # 获取动作
            if hasattr(agent, 'select_action'):
                actions = agent.select_action(states, exploration=False)
            else:
                actions = agent.get_actions(states, exploration=False)

            # 记录数据
            try:
                lead_v = traci.vehicle.getSpeed(env.leader_id)
            except:
                lead_v = 20.0

            follow_v = states[0][0]  # 提取跟随车1的速度
            spacing = states[0][2]  # 提取跟随车1的间距

            all_data[algo]['time'].append(time_s)
            all_data[algo]['lead_v'].append(lead_v)
            all_data[algo]['follow_v'].append(follow_v)
            all_data[algo]['spacing'].append(spacing)

            states, _, done, _ = env.step(actions)
            step += 1

    env.close()

    # ==========================================
    # 绘图：八模型同台竞技的高级学术图表
    # ==========================================
    fig, axes = plt.subplots(2, 1, figsize=(15, 12), sharex=True)

    # 独家定制的 8 色学术对比色卡
    colors = {
        'Traditional_CACC': '#A0AAB2',  # 冷铅灰 (基础对比)
        'MPC_CACC': '#F39C12',  # 明黄 (高级控制对比)
        'DQN': '#FFB7B2',  # 浅粉 (表现较差的RL)
        'DDPG': '#1982C4',  # 湖蓝
        'MAPPO': '#8AC926',  # 薄荷绿
        'PI-MAPPO (w/o Asym)': '#E67E22',  # 深橙色 (消融变体)
        'PI-MAPPO (完整版)': '#9B59B6',  # 尊贵紫 (核心模型)
        'PI-MAPPO (w/o AEB)': '#E74C3C'  # 王牌红 (最佳模型)
    }

    # --------- 图 1：速度跟踪 ---------
    # 先画领头车（最底层，最显眼的基准）
    axes[0].plot(all_data['Traditional_CACC']['time'], all_data['Traditional_CACC']['lead_v'],
                 'k--', linewidth=3.5, label='领头车真实速度 (Leader)', zorder=10)

    for algo in algorithms:
        # 三级视觉层级优化
        is_pi = 'PI-MAPPO' in algo
        is_mpc = 'MPC' in algo

        if is_pi:
            lw, alpha, z_order = 2.5, 0.95, 5  # PI系列最粗、最亮、最上层
        elif is_mpc:
            lw, alpha, z_order = 2.0, 0.8, 4  # MPC 稍细
        else:
            lw, alpha, z_order = 1.5, 0.5, 2  # 普通基线细线、半透明、底层

        axes[0].plot(all_data[algo]['time'], all_data[algo]['follow_v'],
                     color=colors[algo], linewidth=lw, alpha=alpha, label=f'{algo}', zorder=z_order)

    axes[0].set_ylabel('速度 (m/s)', fontsize=14, fontweight='bold')
    axes[0].set_title('八模型全景对比：连续平滑工况下的速度跟踪能力', fontsize=16, fontweight='bold', pad=10)

    # 优化图例：分3行排列，防止遮挡曲线
    axes[0].legend(loc='lower right', ncol=3, fontsize=11, framealpha=0.9)

    # --------- 图 2：间距保持 ---------
    axes[1].axhline(y=15.0, color='k', linestyle=':', linewidth=2.5, label='期望间距 (15m)', zorder=10)

    for algo in algorithms:
        is_pi = 'PI-MAPPO' in algo
        is_mpc = 'MPC' in algo

        if is_pi:
            lw, alpha, z_order = 2.5, 0.95, 5
        elif is_mpc:
            lw, alpha, z_order = 2.0, 0.8, 4
        else:
            lw, alpha, z_order = 1.5, 0.5, 2

        axes[1].plot(all_data[algo]['time'], all_data[algo]['spacing'],
                     color=colors[algo], linewidth=lw, alpha=alpha, label=f'{algo}', zorder=z_order)

    axes[1].set_ylabel('车间距 (m)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('仿真时间 (s)', fontsize=14, fontweight='bold')
    axes[1].set_title('八模型全景对比：高精度速度跟踪下的间距稳定性验证', fontsize=16, fontweight='bold', pad=10)
    axes[1].legend(loc='upper right', ncol=3, fontsize=11, framealpha=0.9)

    for ax in axes:
        ax.grid(True, linestyle='--', alpha=0.6)
        # 限制 X 轴范围，完美呈现 10秒起步 + 后续波动
        ax.set_xlim(0, 40)
        ax.tick_params(axis='both', which='major', labelsize=12)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "eight_models_perfect_tracking.png")
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"\n📊 完美！八模型全景跟踪验证图表已生成至：{save_path}")


if __name__ == "__main__":
    run_perfect_tracking_eight_models()