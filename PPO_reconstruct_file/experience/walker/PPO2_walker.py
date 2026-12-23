
'''
从 PPO2.py 独立复制。Walker 对照实验入口为 train_walker_ablation.py。
'''


from pathlib import Path
import sys

# 独立运行此文件时也能加载 PPO_reconstruct_file 下的共享配置和环境封装。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import LEGACY_PPO_CONFIG as PPO_COBFIG, TRAIN_ITERATIONS, WALKER_ABLATION  # 先设置 OpenMP 等待策略
import torch
import torch.nn.functional as F
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
import os
import time
import numpy as np
from torch import nn
import copy
from contextlib import closing, ExitStack
from PPO2_utils import get_devices, make_rollout_model, prepare_update, sync_rollout_model
from PPO2_utils import mlp, Memory, gymEnvWrapper, resume_scalar_writer, online_eval_env
from torch.distributions import Normal, Categorical

class Actor(nn.Module):
    def __init__(self, config, s_dim: int, hidden_dims ,a_dim: int, act=None, out_act=None, dropout=0.,layernorm=True):
        super().__init__()
        self.config = config
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=act ,out_act=out_act, dropout=dropout,layernorm=layernorm)

        self.log_std = nn.Parameter(torch.zeros(1, a_dim))

    def forward(self, s: torch.Tensor):
        # 这一步等价于原来的 l1、l2、mean_layer 连在一起
        mean = self.backbone(s)
        if self.config['walker']['tanh_mean']:
            mean = torch.tanh(mean)
        if s.dim() == 1:
            log_std = self.log_std.squeeze(0)
        else:
            log_std = self.log_std.expand_as(mean)
        # log_std 仍然是单独的参数，只在这里展开
        #log_std = self.log_std.expand_as(mean)
        log_std = torch.clamp(log_std, self.config['PPO']['log_std_min'], self.config['PPO']['log_std_max'])
        std = torch.exp(log_std)
        return mean, std
    

# 新增：离散动作用的 Actor（输出 logits）
class ActorDiscrete(nn.Module):
    def __init__(self, config, s_dim: int, hidden_dims, a_dim: int):
        super().__init__()
        self.config = config
        # 输出维度为 a_dim (logits)
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=getattr(nn, config['PPO']['activation'])(), out_act=None,
                            dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])

    def forward(self, s: torch.Tensor):
        logits = self.backbone(s)  # no tanh
        return logits

class Critic(nn.Module):
    def __init__(self, config, s_dim: int, hidden_dims ,a_dim: int, act=None, out_act=None, dropout=0.,layernorm=True):
        super().__init__()
        self.config = config
        self.backbone = mlp(s_dim, hidden_dims, a_dim, act=act ,out_act=out_act, dropout=dropout,layernorm=layernorm)

    def forward(self, s: torch.Tensor):
        v_out = self.backbone(s)
        return v_out

    
class PolicyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        act = getattr(nn, config['PPO']['activation'])()
        # 支持离散/连续分支
        if self.config.get('discrete', False):
            self.P = ActorDiscrete(config, config['s_dim'], 2 * [config['PPO']['policy_mlp_dim']], config['a_dim'])
        else:
            self.P = Actor(config, config['s_dim'], 2 * [config['PPO']['policy_mlp_dim']], config['a_dim'],
                           act=act, dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])
        self.V = Critic(config, config['s_dim'], 2 * [config['PPO']['policy_mlp_dim']], 1,
                        act=act, dropout=config['PPO']['dropout'], layernorm=config['PPO']['layernorm'])

    def pi(self, s: torch.Tensor, return_dist: bool = False, return_mean: bool = False):
        ''' 策略网络前向传播，支持离散/连续 '''
        if self.config.get('discrete', False):
            logits = self.P(s)
            if return_mean:
                # --- 修改：如果是评估/确定性测试，直接返回概率最大的动作索引 ---
                return torch.argmax(logits, dim=-1)
            dist = Categorical(logits=logits)
            if return_dist:
                return dist
            action = dist.sample()  # shape: [batch] (LongTensor)
            return action
        else:
            mean, std = self.P(s)
            if return_mean:
                return mean
            dist = Normal(mean, std)
            if return_dist:
                return dist
            action = dist.sample()
            return action
    
    
    def value(self, s: torch.Tensor):
        v_out = self.V(s)
        return v_out
    
def reference_learning_rate(env_steps, initial_lr, block_steps):
    """复现 gym_benchmark/train_long.py，env_steps 是本批采样前已完成的训练环境步数。"""
    # 从第 1 个 block 末开始线性衰减，降到初始值的 10% 后保持。
    first_factor = max(0.1, 1 - max(env_steps - block_steps, 0) / block_steps)
    # 从第 9 个 block 末到第 12 个 block 末，再线性降到上一个平台的 10%。
    progress = min(1, max(env_steps - 9 * block_steps, 0) / (3 * block_steps))
    # 第 16 个 block 末之后，分母随训练步数继续增长。
    tail_divisor = 1 + max(env_steps - 16 * block_steps, 0) / block_steps
    return initial_lr * first_factor * (1 - 0.9 * progress) / tail_divisor


class PPO:
    eval_by_episode = False  # 基础 PPO 的评估横轴始终是学习迭代次数

    def __init__(self, config):
        self.global_seed(config['seed'])
        config['walker'] = {**WALKER_ABLATION, **config.get('walker', {})}
        self.config = config
        self.learn_iterations = 0  # 每完整执行一次 PPO_learn 加 1
        self.max_reward = -float('inf')

        self.rollout_device, self.device = get_devices(config)
        
        self.P_model = PolicyModel(config).to(self.device)
        self.P = self.P_model.P
        self.V = self.P_model.V
        self.pi = self.P_model.pi
        self.value = self.P_model.value
        self.rollout_model = make_rollout_model(self)
        
        ## 优化器
        # 优化器写成一个但是分别设置两个lr
        # if self.config.get('D', {'gp_coef':0}).get('gp_coef', 0) > 0:
        #     betas = [0.5, 0.9]
        # else:
        betas = [0.9, 0.999]

        self.optim = torch.optim.Adam(
            [
                {'params': self.P.parameters() , 'lr': config['PPO']['p_lr'] , 'betas' : betas},
                {'params': self.V.parameters(), 'lr': config['PPO']['v_lr'] ,'betas' : betas},
            ]
        )

    def global_seed(self, seed: int):
        ''' 设置随机种子 '''
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    

    def load_model(self, path: str, *, resume_training=False):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        ## 解析存储地址
        self.config['log_dir'] = os.path.dirname(path)

        self.P.load_state_dict(checkpoint['P_state_dict'])
        self.V.load_state_dict(checkpoint['V_state_dict'])
        sync_rollout_model(self)
        self.optim.load_state_dict(checkpoint['optim_state_dict'])
        torch.set_rng_state(checkpoint['cpu_rng_state'])
        if torch.cuda.is_available() and checkpoint.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        if resume_training:
            # 旧 checkpoint 只记录了回合数，续训时从零开始统计新的学习次数。
            self.learn_iterations = checkpoint.get('learn_iterations', 0)
            self.step = checkpoint.get('training_env_steps', self.learn_iterations * self.config['PPO']['horizon'])
            self.max_reward = checkpoint.get('max_reward', -float('inf'))

        iteration = checkpoint.get('iteration', 0)
        return iteration

    def save_model(self, path: str = None,iteration: int =0, name=''):
        '''
        iteration: 
            'best': 当前训练的episode数 以0开始
            'final': 总训练episode数 = 之后读取时要继续训练的开始episode数
        '''

        name = f'_{name}' if name != '' else ''
        self.model_pth = os.path.join(self.config["log_dir"] , f'model{name}.pth')
        path = path if path is not None else self.model_pth 

        P_model = copy.deepcopy(self.P_model).to('cpu')
        
        torch.save({
            'iteration': iteration,  # 已完成的回合数，兼容已有 checkpoint
            'learn_iterations': self.learn_iterations,
            'training_env_steps': getattr(self, 'step', 0),
            'max_reward': self.max_reward,
            'P_state_dict': P_model.P.state_dict(),
            'V_state_dict': P_model.V.state_dict(),
            'optim_state_dict': self.optim.state_dict(),
            'cpu_rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'numpy_rng_state': np.random.get_state()
        }, path)
        del P_model

    
    def GAE(self,rewards, values, masks_1, masks_2, gamma, lam, last_value=None, MC=False,adv_norm=False):
        ''' 计算GAE优势函数 
        一般来说 参考：https://zhuanlan.zhihu.com/p/512327050 的3.1的做法，
        mask_1 (td_delta) 表示 1-terminate
        mask_2 (gae)     表示  1-(terminate or truncation)
        令done = terminate or truncation 
        truncation 由这里的dataset['index'] 提供

        如果不提供 terminate 则都认为是0, 即 masks_1 全是1  # 这里不提供 若要提供 则需要另外学习这个terminate函数
        如果不提供 last_value 则可以写成是tensor(0)  # 这里逻辑提供了last_value

        return 
        {
            1.advantages 来更新P           使用GAE(λ)
            2.returns    来更新V           这里写两种更新V的方式1.TD(λ) 2.Monte-Carlo(TD(1))
        }
        '''
        if last_value is None:
            last_value = torch.tensor(0.0).to(self.device)

        with torch.no_grad():
            values = torch.cat([values, last_value.unsqueeze(0)])  # batch -> batch+1
            advantages = torch.zeros_like(rewards)
            last_advantage = 0
            if not MC:
                for t in reversed(range(len(rewards))):
                    delta = rewards[t] + gamma * values[t + 1] * masks_1[t] - values[t]
                    advantages[t] = last_advantage = delta + gamma * lam * masks_2[t] * last_advantage

                returns = advantages + values[:-1]
            else:

                future_return = 0
                returns = torch.zeros_like(rewards)
                
                for t in reversed(range(len(rewards))):
                    # 计算 TD(λ) 的优势函数
                    delta = rewards[t] + gamma * values[t + 1] * masks_1[t] - values[t]
                    advantages[t] = last_advantage = delta + gamma * lam * masks_2[t] * last_advantage

                    # 计算 Monte-Carlo 的 returns
                    future_return = rewards[t] + gamma * future_return * masks_2[t]
                    returns[t] = future_return
            if adv_norm:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            del rewards, masks_1, masks_2, values
        
        return advantages, returns # [batch,1] ,[batch,1]
    
    def PPO_learn(self,batch,last_value=None):
        batch, last_value = prepare_update(self, batch, last_value)
        batch_states = batch['states'] # [batch, s_dim]
        batch_actions = batch['actions'] # [batch, a_dim] or [batch,1] for discrete
        rewards = batch['rewards']  # [batch, ]

        with torch.no_grad():
            value = self.value(batch_states).squeeze(-1)
            old_dist = self.pi(batch_states, return_dist=True)
            # 混合模式使用采样端的旧动作概率，完整分布仍供 KL 或裁剪边界计算。
            if 'old_log_probs' in batch:
                p_log_probs = batch['old_log_probs']
            elif self.config.get('discrete', False):
                # batch_actions 存的是 int 或 1D 张量，转换为 long
                acts = batch_actions.view(-1).long()
                p_log_probs = old_dist.log_prob(acts).unsqueeze(-1)  # [batch,1]
                #print(p_log_probs.shape)
            else:
                p_log_probs = old_dist.log_prob(batch_actions).sum(dim=-1, keepdim=True)

        # 计算优势函数
        ## mask 处理
        # 如果batch 有masks_1 这个键
        
        mask_1 = batch['masks_1'] if 'masks_1' in batch else torch.ones_like(rewards) # 最好是使用mask_1 来处理 terminate
        mask_2 = batch['masks_2'] # [batch, ]

        advantages, returns = self.GAE(rewards, value, mask_1, mask_2, 
                                       gamma=self.config['PPO']['gamma'], 
                                       lam=self.config['PPO']['lam'],
                                       last_value=last_value,
                                       adv_norm = self.config['PPO'].get('adv_norm', False))        
        advantages = advantages.reshape(-1,1)
        returns = returns.reshape(-1,1)
        

        ppo_mini_batch_size = self.config['PPO']['mini_batch_size']

        for k in range(self.config['PPO']['K_epochs']):
            # 随机打乱数据顺序,
            new_index = torch.randperm(batch_states.shape[0])
            indexs = [new_index[i : i + ppo_mini_batch_size] for i in range(0, batch_states.shape[0], ppo_mini_batch_size)]
            for index in indexs:
                mini_batch_states = batch_states[index]
                mini_batch_actions = batch_actions[index]
                mini_log_probs = p_log_probs[index]   ### 
                mini_advantages = advantages[index]
                mini_returns = returns[index]

                # 计算新的log概率
                p_dist = self.pi(mini_batch_states, return_dist=True)
                if self.config.get('discrete', False):
                    acts_m = mini_batch_actions.reshape(-1).long()  # [batch,1] -> [batch,]
                    new_log_probs = p_dist.log_prob(acts_m).unsqueeze(-1)
                    dist_entropy = p_dist.entropy().unsqueeze(-1).mean()  # entropy per-sample -> mean
                else:
                    new_log_probs = p_dist.log_prob(mini_batch_actions).sum(dim=-1, keepdim=True)
                    dist_entropy = (p_dist.entropy().sum(dim=-1)).mean()

                # 计算比例
                ratio = torch.exp(new_log_probs - mini_log_probs)

                # 计算策略损失
                surr1 = ratio * mini_advantages
                eps = self.config['PPO']['clip_epsilon']
                surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * mini_advantages
                policy_loss = -torch.min(surr1, surr2).mean() - self.config['PPO']['ent_weight'] * dist_entropy

                # 计算价值损失
                value_pred = self.value(mini_batch_states) # [batch,1]
                value_loss = F.mse_loss(value_pred, mini_returns)

                value_loss = self.config['PPO']['value_loss_coef'] * value_loss

                loss = policy_loss + value_loss

                # 更新所有网络
                self.optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.P.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.V.parameters(), 0.5)
                self.optim.step()

        self.learn_iterations += 1
        sync_rollout_model(self)

    
    def _init_logging(self ,resume: bool = False, start_iteration: int =0):
        '''
        resume: 是否是续训。如果是 True，则复用现有的 log_dir。
        '''
        if not resume:
            # 新训练：创建新目录
            current_time = time.strftime("%Y%m%d-%H%M%S")
            ## 当前文件地址的父文件夹
            log_root = Path(__file__).resolve().parent / self.config["log_dir"]
            self.config["log_dir"] = str(log_root / self.config['algo'] / current_time)
        else:
            # 续训：log_dir 已经在 load_model 里被设置成了 checkpoint 所在的目录
            print(f"Resuming logging in existing directory: {self.config['log_dir']}")
        
        os.makedirs(self.config["log_dir"] , exist_ok=True)
        # 一个训练目录对应一个 run。每条曲线的横轴由 add_scalar 的 step 决定。
        if resume:
            by_iteration = self.config.get('num_iterations') is not None
            next_eval = start_iteration + 1 if self.eval_by_episode and not by_iteration else self.learn_iterations + 1
            if by_iteration and self.learn_iterations == 0:
                next_eval = 0  # train 将重新评估初始策略
            self.writer = resume_scalar_writer(self.config["log_dir"], start_iteration, next_eval,
                                               next_diagnostic=self.learn_iterations + 1)
        else:
            self.writer = SummaryWriter(log_dir=self.config["log_dir"])
        
        print("Logging to:", self.config["log_dir"])
        

        self.eval_history = []

        # 保存配置文件
        self.save_config()
    
    def save_config(self, path: str= None):
        path = path if path is not None else f"{self.config['log_dir']}/config.json"
        import json
        with open(path, 'w') as f:
            json.dump(self.config, f, indent=4)

    
    def env_action(self, raw_action):
        # wrapper 对环境动作做 clip 和缩放，buffer 始终保存原始高斯样本。
        if self.config['walker']['tanh_action']:
            return raw_action.tanh()
        return raw_action

    def explore_env(self, env_wrapper):

        #while episode_num < max_episodes:
        while True:
            offset = len(self.memory)
            if self.extra_envs and offset % self.segment_steps == 0:
                lane = offset // self.segment_steps
                env_wrapper, self.state, self.episode_reward = self.lanes[lane]
            self.step += 1

            # 与环境交互一步
            state_tensor = torch.as_tensor(self.state, dtype=torch.float32)
            # 离散索引由 wrapper 转成整数，连续动作仍由 wrapper 缩放。
            action = self.rollout_model.pi(state_tensor.unsqueeze(0)).detach().reshape(-1)
            next_state, reward, done, info = env_wrapper.step(self.state, self.env_action(action))

            mask_1 = 1.0 - info['terminate']
            # mask: 1 - done，用于 GAE 中的 masks_2
            mask_2 = 1.0 - done
            learn_reward = reward
            segment_end = self.segment_steps is not None and (offset + 1) % self.segment_steps == 0
            if (done or segment_end) and not info['terminate']:
                # 时间截断仍需 bootstrap。先计入截断末状态的价值，避免 GAE 使用 reset 后的状态。 给计算GAE时 使用 values[t + 1] 的做法 打的补丁，避免V[t+1]取到reset 后的状态
                # PPO_file\PPO.py 的计算GAE的方法 不需要这个补丁, 因为 保存了每一步真实的 s_，可直接计算 critic(s_) 当前这样做的方法是节省内存
                with torch.no_grad():
                    learn_reward = reward + self.config['PPO']['gamma'] * self.rollout_model.value(next_state).squeeze(-1)
                mask_1 = torch.zeros_like(mask_1)
                mask_2 = torch.zeros_like(mask_2)  # GAE 在段末停止，环境只在回合结束后 reset
            self.memory.push(state_tensor, action, learn_reward, mask_1, mask_2)

            self.state = next_state
            self.episode_reward += reward

            # episode 结束：统计一下回报，重新 reset
            if done:
                self.writer.add_scalar('Episode Reward', self.episode_reward, self.episode_num)
                self.train_return.append(self.episode_reward)
                self.episode_num += 1
                target = f"/{self.max_episodes}" if self.max_episodes is not None else ""
                print(f"Episode {self.episode_num}{target}, Reward: {self.episode_reward}")
                
                if self.max_episodes is not None and self.episode_num >= self.max_episodes:
                    return None
                self.state = env_wrapper.reset()
                self.episode_reward = 0.0
            
            if self.extra_envs and segment_end:
                self.lanes[lane] = (env_wrapper, self.state, self.episode_reward)
            if len(self.memory) == self.horizon:
                mem = self.memory.sample()
                batch = {
                    'states': torch.stack(mem.state).to(self.rollout_device),
                    'actions': torch.stack(mem.action).to(self.rollout_device),
                    'rewards': torch.stack(mem.reward).to(self.rollout_device),
                    'masks_1': torch.stack(mem.mask_1).to(self.rollout_device),
                    'masks_2': torch.stack(mem.mask_2).to(self.rollout_device),
                }
                return batch

    def train_init(self, env_wrapper, num_episodes, model_path: str = None):
        """训练前的初始化工作"""
        if model_path is not None and os.path.exists(model_path):
            start_iter = self.load_model(model_path, resume_training=True)
            resume = True
        else:
            resume = False
            start_iter = 0
            self.learn_iterations = 0
            self.step = 0
            self.max_reward = -float('inf')

        self._init_logging(resume=resume, start_iteration=start_iter)

        self.horizon = self.config['PPO']['horizon']
        self.max_episodes = num_episodes
        self.eval_interval = (self.config['iteration_eval']['interval'] if num_episodes is None
                              else self.config['PPO']['eval_interval'])

        self.episode_num = start_iter
        self.episode_reward = 0.0
        self.train_return = []
        
        self.state = env_wrapper.reset()
        self.memory = Memory(fields=('state', 'action', 'reward', 'mask_1', 'mask_2')) 

    def eval_and_save(self, env_wrapper):
        """每完成 eval_interval 次 PPO_learn 评估一次，横轴为学习迭代次数。"""
        if self.eval_interval > 0 and self.learn_iterations % self.eval_interval == 0:
            avg_reward = self.evaluate(env_wrapper, self.config['PPO']['eval_episodes'])
            self.writer.add_scalar('Eval/Average Return', avg_reward, self.learn_iterations)
            self.eval_history.append((self.learn_iterations, avg_reward))
            if avg_reward > self.max_reward:
                self.max_reward = avg_reward
                self.save_model(name='best', iteration=self.episode_num)
                self.writer.add_scalar('Eval/Best Return', self.max_reward, self.learn_iterations)
                print(f"New best model saved with average return: {self.max_reward}")

    def train_post(self, env_wrapper):
        """训练结束后的收尾工作"""
        self.save_model(name='final', iteration=self.episode_num)
        for_best_model_eval = self.eval_interval > 0 and os.path.isfile(
            os.path.join(self.config['log_dir'], 'model_best.pth'))
        self.evaluate(env_wrapper, 10, for_best_model_eval=for_best_model_eval,for_eval_data=self.config['collect_eval_data'])

    
    def train(self, env_wrapper, num_episodes=None, model_path: str = None, *, num_iterations=None):
        """二选一：训练到指定回合数，或训练到累计完成 N 次 PPO_learn。"""
        if (num_episodes is None) == (num_iterations is None):
            raise ValueError("Specify exactly one of num_episodes and num_iterations")
        if num_iterations is not None and (type(num_iterations) is not int or num_iterations < 1):
            raise ValueError("num_iterations must be a positive integer")
        self.config.update(num_episodes=num_episodes, num_iterations=num_iterations)
        self.train_env = env_wrapper

        self.train_init(self.train_env, num_episodes, model_path)
        settings = self.config['walker']
        use_lr_decay = settings['lr_decay']
        self.segment_steps = settings['gae_segment_steps']
        self.extra_envs = []

        with closing(self.writer), online_eval_env(self.config) as self.eval_env, ExitStack() as lanes:
            num_envs = settings['num_envs']
            if self.segment_steps is not None and (self.segment_steps <= 0 or self.horizon % self.segment_steps):
                raise ValueError("gae_segment_steps must divide the rollout horizon")
            if num_envs < 1 or (num_envs > 1 and (self.segment_steps or 0) * num_envs != self.horizon):
                raise ValueError("Each sampling lane must contribute one complete GAE segment")
            self.lanes = [(env_wrapper, self.state, self.episode_reward)]
            for lane in range(1, num_envs):
                extra = lanes.enter_context(gym.make(self.config['id']))
                self.extra_envs.append(extra)
                extra.reset(seed=self.config['seed'] + 10000 * lane)
                wrapper = gymEnvWrapper(extra, self.config)
                self.lanes.append((wrapper, wrapper.reset(), 0.0))
            if num_iterations is not None and self.learn_iterations == 0:
                self.eval_and_save(self.eval_env)  # 第 0 次是更新前的基线
            while num_iterations is None or self.learn_iterations < num_iterations:
                if num_episodes is not None and self.episode_num >= num_episodes:
                    break
                if use_lr_decay:
                    lr = reference_learning_rate(self.step, **self.config['PPO']['reference_lr_decay'])
                    for group in self.optim.param_groups:  # Actor 和 Critic 使用同一学习率
                        group['lr'] = lr
                batch = self.explore_env(self.train_env)
                if batch is None:
                    break

                last_value = self.rollout_model.value(torch.as_tensor(self.state, dtype=torch.float32).unsqueeze(0)).squeeze().to(self.rollout_device)
                self.PPO_learn(batch, last_value)
                if not self.config.get('discrete', False):
                    raw = batch['actions']
                    for i, std in enumerate(self.P.log_std.detach().clamp(
                            self.config['PPO']['log_std_min'], self.config['PPO']['log_std_max']).exp().flatten()):
                        self.writer.add_scalar(f'Policy/std_{i + 1}', std.item(), self.learn_iterations)
                    self.writer.add_scalar('Policy/raw_outside_bounds', (raw.abs() > 1).float().mean().item(), self.learn_iterations)
                    sent = self.env_action(raw).clamp(-1, 1)
                    self.writer.add_scalar('Policy/action_at_bound', (sent.abs() == 1).float().mean().item(), self.learn_iterations)
                if use_lr_decay:
                    self.writer.add_scalar('LearningRate/ActorAndCritic', lr, self.learn_iterations)
                self.eval_and_save(self.eval_env)
                self.memory.clear()

            self.train_post(self.eval_env)
                
    
    def evaluate(self, env_wrapper, num_episodes: int,for_best_model_eval=False,best_model_path=None,for_eval_data=False) -> float:
        if for_best_model_eval:
            best_model_path = best_model_path if best_model_path is not None else os.path.join(self.config["log_dir"] , 'model_best.pth')
            self.load_model(best_model_path)
        
        if for_eval_data:
            states = []
            actions = []
        
        total_reward = []
        total_step = []
        for episode in range(num_episodes):
            state = env_wrapper.reset()
            done = False
            episode_reward = 0.0
            episode_steps = 0
            
            while not done:

                state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
                action = self.rollout_model.pi(state_tensor,return_mean=True).squeeze(0).detach()
                if for_eval_data:
                    states.append(state.cpu().numpy())  
                    actions.append(action.cpu().numpy())
                next_state, reward, done, info = env_wrapper.step(state, self.env_action(action))
                episode_reward += reward
                episode_steps += 1
                state = next_state

                
            total_reward.append(episode_reward.cpu().numpy())
            total_step.append(episode_steps)
        #avg_reward_step = [reward/step for reward, step in zip(total_reward, total_step)]

        if for_eval_data:
            np.savez(os.path.join(self.config["log_dir"] , 'eval_data.npz'), states=np.array(states), actions=np.array(actions),index = np.array(total_step))

        if for_best_model_eval:
            episode_avg_rewards = sum(total_reward) / num_episodes
            np.savez(os.path.join(self.config["log_dir"] , 'eval_rewards.npz'), episode_rewards=total_reward, episode_avg_rewards=episode_avg_rewards)
            return episode_avg_rewards , total_reward  

        return np.mean(total_reward)
    
if __name__ == "__main__":

    '''
    直接专用终端运行
    FreeRL> python PPO_reconstruct_file/experience/walker/PPO2_walker.py
    '''
    torch.set_num_threads(PPO_COBFIG['cpu_threads'])

    

    with gym.make(PPO_COBFIG['id']) as env:
        env.reset(seed=PPO_COBFIG['seed'])
        env_wrapper = gymEnvWrapper(env, PPO_COBFIG)
        ppo = PPO(PPO_COBFIG)
        ppo.train(env_wrapper, num_iterations=TRAIN_ITERATIONS[PPO_COBFIG['id']])

    #ppo.evaluate(env_wrapper, num_episodes=10, for_best_model_eval=True,best_model_path='logs/Pendulum-v1/GAIL/20251218-111642/model_best.pth')
    ###
