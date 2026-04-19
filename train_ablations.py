import numpy as np
import time
import os
import warnings
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

from cacc_real_time_env import CACCRealTimeEnv
from pi_mappo import PI_MAPPO  # 确保此处导入的是修改了 __init__ 支持 use_aeb 和 use_asym 的版本


# ==========================================
# 1. 完全复刻原版的自动化早停机制
# ==========================================
class EarlyStopping:
    def __init__(self, patience=50, min_delta=1.0, window_size=20, min_episodes=250):
        self.patience = patience
        self.min_delta = min_delta
        self.window_size = window_size
        self.min_episodes = min_episodes
        self.best_ma = -np.inf
        self.counter = 0
        self.reward_history = []

    def check(self, episode_reward, episode):
        self.reward_history.append(episode_reward)
        if episode < self.min_episodes or len(self.reward_history) < self.window_size:
            return False, 0.0
        current_ma = np.mean(self.reward_history[-self.window_size:])
        if current_ma > self.best_ma + self.min_delta:
            self.best_ma = current_ma
            self.counter = 0
        else:
            self.counter += 1
        should_stop = self.counter >= self.patience
        return should_stop, current_ma


# ==========================================
# 2. 完全复刻的消融实验主控类
# ==========================================
class Ablation_Trainer:
    def __init__(self, variant_name, use_aeb, use_asym):
        self.variant_name = variant_name
        self.use_aeb = use_aeb
        self.use_asym = use_asym

        self.config = self.get_default_config()
        self.training_start_time = datetime.now()
        self.training_dir = self._create_training_dir()

        # 针对6车编队，跟随车数量设置为5
        # 确保 cacc_real_time_env.py 中支持 num_followers=5 的参数传入
        self.env = CACCRealTimeEnv(self.config['environment'], num_followers=5)

        self.agent = PI_MAPPO(
            num_agents=5,  # 5辆跟随车
            state_dim=9,
            action_dim=1,
            config=self.config['algorithm'],
            use_aeb=self.use_aeb,
            use_asym=self.use_asym
        )

        self.episode_rewards = []
        self.actor_losses = []
        self.critic_losses = []
        self.best_reward = -float('inf')

        self.log_file = os.path.join(self.training_dir, f"training_{self.variant_name}.log")
        self.writer = SummaryWriter(log_dir=os.path.join(self.training_dir, 'tensorboard'))

        plt.ion()
        self.fig, self.axs = plt.subplots(3, 1, figsize=(10, 12))
        self.fig.canvas.manager.set_window_title(f'{self.variant_name} 实时训练监控')

        # 容忍50回合不提升，最小训练250回合
        self.early_stopping = EarlyStopping(patience=50, min_delta=0.5, window_size=20, min_episodes=250)

    def get_default_config(self):
        return {
            'environment': {
                'scenario_type': 'straight',  # 使用标准的直道场景进行消融训练
                'gui': False,
                'max_steps_per_episode': 500,
            },
            'algorithm': {
                'lr_actor': 1e-4, 'lr_critic': 3e-4, 'gamma': 0.99,
                'K_epochs': 10, 'eps_clip': 0.2, 'entropy_coef': 0.01,
            },
            'training': {
                'num_episodes': 1500, 'save_interval': 50, 'plot_interval': 10
            }
        }

    def _create_training_dir(self):
        timestamp = self.training_start_time.strftime('%Y%m%d_%H%M%S')
        training_dir = f"ablation_results_{self.variant_name}_{timestamp}"
        for subdir in ['models', 'logs', 'plots', 'tensorboard']:
            os.makedirs(os.path.join(training_dir, subdir), exist_ok=True)
        return training_dir

    def _log_message(self, message):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] {message}\n"
        print(log_entry.rstrip())
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_entry)

    def live_plot(self, episode):
        """实时动态图表，完全复刻原版"""
        for ax in self.axs:
            ax.cla()

        episodes = range(1, len(self.episode_rewards) + 1)

        self.axs[0].plot(episodes, self.episode_rewards, 'b-', alpha=0.4, label='回合奖励')
        window = min(10, len(self.episode_rewards))
        if window > 1:
            rewards_ma = np.convolve(self.episode_rewards, np.ones(window) / window, mode='valid')
            self.axs[0].plot(range(window, len(self.episode_rewards) + 1), rewards_ma, 'r-', linewidth=2,
                             label=f'滑动平均 ({window})')
        self.axs[0].set_title(f'[{self.variant_name}] 团队总奖励 (当前回合: {episode})')
        self.axs[0].set_ylabel('Reward')
        self.axs[0].legend()
        self.axs[0].grid(True, alpha=0.3)

        self.axs[1].plot(episodes, self.actor_losses, 'g-', label='Actor Loss')
        self.axs[1].set_title('策略网络损失 (Actor Loss)')
        self.axs[1].set_ylabel('Loss')
        self.axs[1].legend()
        self.axs[1].grid(True, alpha=0.3)

        self.axs[2].plot(episodes, self.critic_losses, 'm-', label='Critic Loss')
        self.axs[2].set_title('价值网络损失 (Critic Loss)')
        self.axs[2].set_xlabel('回合 (Episode)')
        self.axs[2].set_ylabel('Loss')
        self.axs[2].legend()
        self.axs[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.draw()
        plt.pause(0.01)
        plt.savefig(os.path.join(self.training_dir, 'plots', 'live_training_progress.png'))

    def train(self):
        self._log_message(f"🚀 开始训练消融变体: {self.variant_name} (AEB={self.use_aeb}, Asym={self.use_asym})")

        for episode in range(1, self.config['training']['num_episodes'] + 1):
            states = self.env.reset()
            episode_reward = 0
            done = False
            step = 0

            pbar = tqdm(range(self.config['environment']['max_steps_per_episode']),
                        desc=f"{self.variant_name} 回合 {episode:3d}/{self.config['training']['num_episodes']}",
                        leave=False)

            while not done and step < self.config['environment']['max_steps_per_episode']:
                actions = self.agent.select_action(states, exploration=True)
                next_states, rewards, done, info = self.env.step(actions)

                self.agent.buffer.rewards.append(rewards)
                self.agent.buffer.is_terminals.append(done)

                states = next_states
                episode_reward += sum(rewards)
                step += 1
                pbar.update(1)

            pbar.close()

            # PPO 网络更新
            actor_loss, critic_loss = self.agent.update()

            self.episode_rewards.append(episode_reward)
            self.actor_losses.append(actor_loss)
            self.critic_losses.append(critic_loss)

            self.writer.add_scalar('Reward/Total_Team_Reward', episode_reward, episode)
            self.writer.add_scalar('Loss/Actor_Loss', actor_loss, episode)
            self.writer.add_scalar('Loss/Critic_Loss', critic_loss, episode)

            self._log_message(
                f"回合 {episode:3d} 完成 | 奖励：{episode_reward:7.2f} | "
                f"A_Loss: {actor_loss:.4f} | C_Loss: {critic_loss:.4f}"
            )

            if episode % self.config['training']['plot_interval'] == 0:
                self.live_plot(episode)

            # 保存最佳模型
            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                # 统一保存到外部 models 文件夹供后续评估读取
                os.makedirs('models', exist_ok=True)
                best_model_path = os.path.join('models', f'best_{self.variant_name.lower()}.pth')
                self.agent.save_models(best_model_path)
                self._log_message(f"🎉 发现最佳模型！奖励提升至：{episode_reward:.2f}")

            # 定期保存检查点
            if episode % self.config['training']['save_interval'] == 0:
                checkpoint_path = os.path.join(self.training_dir, 'models', f'checkpoint_ep{episode:04d}.pth')
                self.agent.save_models(checkpoint_path)

            # 自动化早停检测
            should_stop, current_ma = self.early_stopping.check(episode_reward, episode)
            if episode >= self.early_stopping.min_episodes:
                self._log_message(
                    f"   [早停监控] 滑动平均: {current_ma:.2f} | 历史最佳: {self.early_stopping.best_ma:.2f} | 失去耐心: {self.early_stopping.counter}/{self.early_stopping.patience}")

            if should_stop:
                self._log_message(
                    f"🛑 {self.variant_name} 触发自动早停！(在回合 {episode} 终止，最终滑动平均: {current_ma:.2f})")
                break

        self.env.close()
        self.writer.close()
        plt.ioff()
        plt.close(self.fig)
        self._log_message(f"🏁 {self.variant_name} 训练阶段全部结束！\n")


if __name__ == "__main__":
    # 依次严格训练两个核心消融模型

    # 1. 训练失去 AEB 护盾兜底的模型
    trainer_no_aeb = Ablation_Trainer(variant_name="pimappo_no_aeb", use_aeb=False, use_asym=True)
    trainer_no_aeb.train()

    # 2. 训练失去 非对称残差约束 的模型
    trainer_no_asym = Ablation_Trainer(variant_name="pimappo_no_asym", use_aeb=True, use_asym=False)
    trainer_no_asym.train()