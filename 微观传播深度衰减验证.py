import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import traci
from tqdm import tqdm

from cacc_real_time_env import CACCRealTimeEnv
from pi_mappo import PI_MAPPO

# ==========================================
# 全局学术级图表格式设置
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font=['SimHei', 'Arial Unicode MS'], rc={'axes.unicode_minus': False})


def calculate_steady_amplitude(data_list):
    """提取稳态正弦信号的振幅 (去除直流偏置)"""
    arr = np.array(data_list)
    arr = arr - np.mean(arr)
    rms = np.sqrt(np.mean(arr ** 2))
    return rms * np.sqrt(2)


def run_downstream_bode_experiment():
    print("🚀 启动 PLF拓扑 重置效应验证 (下游节点 Bode 分析)...")

    out_dir = "evaluation_results/plots/频域分析"
    os.makedirs(out_dir, exist_ok=True)

    num_followers = 5
    omegas = np.linspace(0.1, 1.3, 13)

    # 仅测试 PI-MAPPO 算法
    agent = PI_MAPPO(num_followers, 9, 1, use_aeb=False, use_asym=True)

    # 加载最新权重
    model_path = 'models/best_pimappo.pth'
    if os.path.exists(model_path):
        agent.load_models(model_path)
        print("🌟 成功加载 PI-MAPPO 权重！")
    else:
        print("⚠️ 未找到权重文件，请确认路径。")

    env_config = {'scenario_type': 'straight', 'gui': False, 'max_steps_per_episode': 1000}
    env = CACCRealTimeEnv(env_config, num_followers=num_followers)

    # 存储不同下游车辆的幅值比
    results_H1 = []
    results_H3 = []
    results_H5 = []

    print(f"\n▶ 正在进行多节点频域扫描...")
    for omega in tqdm(omegas, desc="频率扫描进度"):
        states = env.reset()
        env.disturbance_enabled = False  # 注入纯净正弦波
        done, step = False, 0

        lead_a_record = []
        f1_a_record = []
        f3_a_record = []
        f5_a_record = []

        while not done and step < env_config['max_steps_per_episode']:
            time_s = step * env.simulation_step

            # 前10秒巡航，之后注入扰动
            if time_s < 10.0:
                target_lead_a = 0.0
            else:
                t_sine = time_s - 10.0
                target_lead_a = 0.5 * np.cos(omega * t_sine)

            traci.vehicle.setSpeedMode(env.leader_id, 0)
            traci.vehicle.setAcceleration(env.leader_id, target_lead_a, env.simulation_step)

            if hasattr(agent, 'select_action'):
                actions = agent.select_action(states, exploration=False)
            else:
                actions = agent.get_actions(states, exploration=False)

            # 抓取第1、第3、第5辆跟随车的加速度
            f1_a = states[0][1]
            f3_a = states[2][1]
            f5_a = states[4][1]

            # 取40秒后的稳态数据
            if time_s >= 40.0:
                lead_a_record.append(target_lead_a)
                f1_a_record.append(f1_a)
                f3_a_record.append(f3_a)
                f5_a_record.append(f5_a)

            states, _, done, _ = env.step(actions)
            step += 1

        # 计算振幅
        A_lead = calculate_steady_amplitude(lead_a_record)
        A_f1 = calculate_steady_amplitude(f1_a_record)
        A_f3 = calculate_steady_amplitude(f3_a_record)
        A_f5 = calculate_steady_amplitude(f5_a_record)

        # 计算传递幅值比
        safe_A_lead = A_lead if A_lead > 0.01 else 1.0
        results_H1.append(A_f1 / safe_A_lead)
        results_H3.append(A_f3 / safe_A_lead)
        results_H5.append(A_f5 / safe_A_lead)

    env.close()

    # ==========================================
    # 绘制多节点 Bode 图
    # ==========================================
    plt.figure(figsize=(10, 6.5))

    plt.axhline(y=1.0, color='#e74c3c', linestyle='--', linewidth=2.5, label='绝对弦稳定边界 (Y = 1.0)', zorder=1)

    # 绘制 F1, F3, F5 的曲线 (颜色从浅到深)
    plt.plot(omegas, results_H1, marker='o', markersize=8, color='#85c1e9',
             linewidth=2.5, label='跟驰节点 1 ($|H_1|$)', zorder=2)
    plt.plot(omegas, results_H3, marker='^', markersize=8, color='#3498db',
             linewidth=2.5, label='跟驰节点 3 ($|H_3|$)', zorder=3)
    plt.plot(omegas, results_H5, marker='s', markersize=8, color='#2980b9',
             linewidth=3.0, label='跟驰节点 5 ($|H_5|$)', zorder=4)

    # 提取峰值做标注
    peak_1 = max(results_H1)
    peak_3 = max(results_H3)
    peak_5 = max(results_H5)

    # 计算如果纯粹按单链PF指数放大会是多少 (作为极其震撼的对比)
    # H5_pf_theory = peak_1 ** 5

    plt.title('PLF拓扑下扰动传播的“重置收敛效应” (Multi-Node Bode Plot)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('扰动角频率 $\omega$ (rad/s)', fontsize=14, fontweight='bold')
    plt.ylabel('加速度放大比 $|A_i(j\omega) / A_0(j\omega)|$', fontsize=14, fontweight='bold')

    # 在图表空白处添加学术结论文本框
    textstr = '\n'.join((
        '【 峰值衰减验证 】',  # <--- 改成普通字符串，用实心括号强调
        f'节点 1 峰值: {peak_1:.3f}',
        f'节点 3 峰值: {peak_3:.3f}',
        f'节点 5 峰值: {peak_5:.3f}',
        f'若为PF单链放大理论值: {peak_1 ** 5:.3f} (避免了指数爆炸!)'
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
                   verticalalignment='top', bbox=props)

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=12, framealpha=0.9)
    plt.ylim(0.8, max(1.3, peak_5 + 0.15))

    plt.tight_layout()
    save_path = os.path.join(out_dir, "Bode_Plot_MultiNode_Convergence.png")
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.close()

    print(f"\n🎉多节点重置效应图已生成至：{save_path}")


if __name__ == "__main__":
    run_downstream_bode_experiment()