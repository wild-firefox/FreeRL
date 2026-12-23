
'''
使用一种全新的PPO代码结构
总体逻辑一致，若效果有区别：检查cpu/gpu训练，adv_norm,环境状态归一化。
'''


from config import LEGACY_PPO_CONFIG, PPO_COBFIG, TRAIN_ITERATIONS  # 先设置 OpenMP 等待策略
import torch
import torch.nn.functional as F
import gymnasium as gym
from PPO2 import PPO as BasePPO
import numpy as np
from torch import nn
import math
from PPO2_utils import get_devices, make_rollout_model, prepare_update, sync_rollout_model
from PPO2_utils import mlp, gymEnvWrapper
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
        if not self.config.get('squash_gaussian_action', False):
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
    
class PPO(BasePPO):
    eval_by_episode = True  # 按回合训练时，eval_and_save 使用回合编号

    def __init__(self, config):
        self.global_seed(config['seed'])
        self.config = config

        self.rollout_device, self.device = get_devices(config)
        self.learn_iterations = 0
        self.max_reward = -float('inf')
        algo = config.get('algo', 'PPO').upper()
        self.use_trgppo = algo in ('TRGPPO', 'TRGPPO_NEW_OLD', 'TRGPPO_LR_DECAY')
        self.reverse_gaussian_kl = algo == 'TRGPPO_NEW_OLD' and not config.get('discrete', False)
        if self.use_trgppo:
            trg = config.setdefault('TRGPPO', {})
            if trg.get('delta') is None:
                trg['delta'] = self.cliprange_to_delta(config['PPO']['clip_epsilon'],
                                                       config['a_dim'], config.get('discrete', False),
                                                       self.reverse_gaussian_kl)
            self.trg_delta = float(trg['delta'])
            if not math.isfinite(self.trg_delta) or self.trg_delta <= 0:
                raise ValueError("TRGPPO.delta must be finite and positive")
            trg['kl_direction'] = 'new||old' if self.reverse_gaussian_kl else 'old||new'
            if self.reverse_gaussian_kl:
                self.reverse_log_var_limits = self.get_reverse_log_var_limits(self.trg_delta / config['a_dim'])
        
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
    
    @staticmethod
    def cliprange_to_delta(epsilon, action_dim, discrete, reverse_gaussian_kl=False):
        """用上界 k=1+epsilon 校准预算，连续分支按各自的 KL 方向计算。"""
        if not 0 < epsilon < 1:
            raise ValueError("TRGPPO calibration requires 0 < clip_epsilon < 1")
        log_k = math.log1p(epsilon)
        if discrete:
            # 从均匀策略校准：采样动作的概率从 p 变为 p*k，其余动作按原比例分配。
            if action_dim < 2:
                raise ValueError("Discrete TRGPPO calibration requires at least two actions")
            p = 1.0 / action_dim
            return -p * log_k - (1 - p) * math.log1p(-p * epsilon / (1 - p))
        # 高斯中心动作：各维均值不动，方差缩到 k ** (-2 / D)，联合密度比恰好为 k。
        if reverse_gaussian_kl:
            return log_k + 0.5 * action_dim * math.expm1(-2 * log_k / action_dim)
        return 0.5 * action_dim * math.expm1(2 * log_k / action_dim) - log_k

    @staticmethod
    def get_reverse_log_var_limits(delta_1d):
        # h=0 时 KL(新||旧)=(exp(y)-1-y)/2，其中 y=log v。两根夹住所有可行方差。
        limits = []
        for outside in (-1.0, 1.0):
            inside = 0.0
            while math.expm1(outside) - outside < 2 * delta_1d:
                outside *= 2
            for _ in range(60):
                middle = (inside + outside) / 2
                if math.expm1(middle) - middle <= 2 * delta_1d:
                    inside = middle
                else:
                    outside = middle
            limits.append(inside)
        return limits

    def get_reverse_continuous_trg_bounds(self, old_dist, actions):
        """对本批实际的 b 求新对旧 KL 边界。保留原多维对称候选族，密度比仍是新/旧。"""
        dim = actions.shape[-1]
        z = (actions.double() - old_dist.mean.double()) / old_dist.stddev.double()
        b = z.square().mean(dim=-1, keepdim=True).sqrt()
        delta_1d = self.trg_delta / dim
        y_min, y_max = self.reverse_log_var_limits

        def log_ratio(y, upper):
            # KL(新||旧) <= delta_1d 给出 |h| <= sqrt(2*delta_1d - expm1(y) + y)。
            h_max = (2 * delta_1d - torch.expm1(y) + y).clamp_min(0).sqrt()
            # 固定方差时，均值距 b 最近给出上界，最远给出下界。
            h = torch.minimum(b, h_max) if upper else -h_max
            return 0.5 * (b.square() - y - (b - h).square() * (-y).exp())

        # 先对实际动作定位极值所在的小区间，再细化。端点也参与比较，覆盖 b=0。
        grid = torch.linspace(y_min, y_max, 65, dtype=b.dtype, device=b.device)
        bounds = []
        for upper in (False, True):
            scores = log_ratio(grid, upper)
            idx = scores.argmax(1, keepdim=True) if upper else scores.argmin(1, keepdim=True)
            left = grid[(idx - 1).clamp_min(0)]
            right = grid[(idx + 1).clamp_max(len(grid) - 1)]
            for _ in range(40):
                third = (right - left) / 3
                x1, x2 = left + third, right - third
                f1, f2 = log_ratio(x1, upper), log_ratio(x2, upper)
                go_right = f1 < f2 if upper else f1 > f2
                left = torch.where(go_right, x1, left)
                right = torch.where(go_right, right, x2)
            coarse = scores.gather(1, idx)
            refined = log_ratio((left + right) / 2, upper)
            best = torch.maximum(coarse, refined) if upper else torch.minimum(coarse, refined)
            bounds.append((dim * best).exp().to(actions.dtype))
        return bounds

    def get_discrete_trg_bounds(self, old_log_probs):
        """在 q=p 左右分别解 KL(p || q)=delta，返回采样动作的两个概率比 q/p。"""
        p = old_log_probs.double().exp()
        # 第一列向 0 找下界，第二列向 1 找上界，两列共用同一个二分过程。
        inside = p.expand(-1, 2)
        outside = torch.cat([torch.zeros_like(p), torch.ones_like(p)], dim=1)
        old_terms = torch.xlogy(p, p) + torch.xlogy(1 - p, 1 - p)
        for _ in range(54):
            q = (inside + outside) / 2
            kl = old_terms - torch.xlogy(p, q) - torch.xlogy(1 - p, 1 - q)
            feasible = kl <= self.trg_delta
            inside = torch.where(feasible, q, inside)
            outside = torch.where(feasible, outside, q)
        return (inside / p).to(old_log_probs.dtype).split(1, dim=1)

    def get_continuous_trg_bounds(self, old_dist, actions):
        """按讲义 §6.4 解旧对新的高斯预算边界。多维沿用对称候选族。"""
        dim = actions.shape[-1]
        z = (actions.double() - old_dist.mean.double()) / old_dist.stddev.double()
        b_squared = z.square().mean(dim=-1, keepdim=True)  # b = ||z|| / sqrt(D)
        delta_1d = self.trg_delta / dim

        # 将讲义端点方程里的 t 写成 b*u。约去 b 后，中心动作 b=0 也能直接算。
        # w = (b²*u + 1/u)/(1+b²)，log X = log w + b²*(1-u²)/2。
        def kl_cost(log_u):
            u = log_u.exp()
            w = (b_squared * u + 1 / u) / (1 + b_squared)
            return 0.5 * ((b_squared * u.square() + 1 / u.square()) / (1 + b_squared) - 1) - w.log()

        # u=1 对应旧策略、成本为零。向右求密度比下界，向左求上界。
        inside = b_squared.new_zeros((actions.shape[0], 2))
        outside = torch.ones_like(inside)
        outside[:, 1] = -1
        within_budget = kl_cost(outside) < delta_1d
        while within_budget.any():
            outside = torch.where(within_budget, 2 * outside, outside)
            within_budget = kl_cost(outside) < delta_1d
        for _ in range(48):
            middle = (inside + outside) / 2
            feasible = kl_cost(middle) <= delta_1d
            inside = torch.where(feasible, middle, inside)
            outside = torch.where(feasible, outside, middle)
        u = inside.exp()
        w = (b_squared * u + 1 / u) / (1 + b_squared)
        log_ratio = w.log() + 0.5 * b_squared * (1 - u.square())
        return (dim * log_ratio).exp().to(actions.dtype).split(1, dim=1)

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

            if self.use_trgppo:
                # 旧策略在整批 rollout 上只算一次边界，下面各轮 minibatch 按 index 取。
                if self.config.get('discrete', False):
                    lower, upper = self.get_discrete_trg_bounds(p_log_probs)
                elif self.reverse_gaussian_kl:
                    lower, upper = self.get_reverse_continuous_trg_bounds(old_dist, batch_actions)
                else:
                    lower, upper = self.get_continuous_trg_bounds(old_dist, batch_actions)
                eps = self.config['PPO']['clip_epsilon']
                lower = lower.clamp(max=1.0 - eps)
                upper = upper.clamp(min=1.0 + eps)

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
                if self.use_trgppo:
                    surr2 = torch.clamp(ratio, lower[index], upper[index]) * mini_advantages
                else:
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

    

    def eval_and_save(self, env_wrapper):
        """在训练循环中评估和保存模型"""
        if self.max_episodes is None:
            return super().eval_and_save(env_wrapper)
        # 旧的按回合实验继续使用回合编号。
        if self.config['PPO']['eval_interval'] > 0 and self.episode_num % self.config['PPO']['eval_interval'] == 0 and self.episode_num > 0:
            avg_reward = self.evaluate(env_wrapper, self.config['PPO']['eval_episodes'])
            self.writer.add_scalar('Eval/Average Return', avg_reward, self.episode_num)
            self.eval_history.append((self.episode_num, avg_reward))
            if avg_reward > self.max_reward:
                self.max_reward = avg_reward
                self.save_model(name='best', iteration=self.episode_num)
                self.writer.add_scalar('Eval/Best Return', self.max_reward, self.episode_num)
                print(f"New best model saved with average return: {self.max_reward}")

    
if __name__ == "__main__":

    '''
    直接专用终端运行
    FreeRL> python GAIL_file/PPO2.py
    '''
    torch.set_num_threads(PPO_COBFIG['cpu_threads'])

    

    from train_ppo_trpo import train_one
    algo = PPO_COBFIG['algo']
    if algo in ('PPO', 'PPO_lr_decay'):
        train_one(PPO_COBFIG['id'], algo, PPO_COBFIG['seed'],
                  num_iterations=TRAIN_ITERATIONS[PPO_COBFIG['id']])
    else:
        train_one(LEGACY_PPO_CONFIG['id'], algo, LEGACY_PPO_CONFIG['seed'], agent_class=PPO, num_episodes=500)

    #ppo.evaluate(env_wrapper, num_episodes=10, for_best_model_eval=True,best_model_path='logs/Pendulum-v1/GAIL/20251218-111642/model_best.pth')
    ###
