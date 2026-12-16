"""用同版本、同任务的参照，分开列出训练参数、网络实现和实验开关。

读取公开成绩所附证据和已完成的成对实验。只比较设置，不跨评价协议计算差值。
"""
from collect import DATA, group, records
from tables import table


# 只列与六项主实验直接对应的配方。单独列出 Humanoid 的两个预算参照。
PUBLIC = [
    ('LunarLander-v3', 'SB3 社区模型', 'SB3 社区', None),
    ('BipedalWalker-v3', 'SB3 模型卡', 'SB3', 'Zoo Walker v3'),
    ('Humanoid-v5', 'pdarl 论文 PPO', 'pdarl', None),
    ('Humanoid-v5', 'SLM-Lab PPO', 'SLM-Lab', 'SLM-Lab Humanoid v5'),
    ('MultiRoom-N6', 'SB3 PPO · DMGT 论文', 'SB3 · DMGT 基线', None),
    ('MultiRoom-N6', '公开探索项目', 'PPO-LSTM', None),
    ('Seaquest-v5', 'CleanRL JAX + EnvPool', 'CleanRL JAX', 'CleanRL Seaquest JAX'),
    ('DistShift1 → 2', 'SB3 2.8.0 复跑', 'SB3 2.8.0', 'SB3 2.8.0 DistShift1'),
]


def _settings(runs):
    # 训练预算用实测更新数计算。对照组仅在同样种子、同样步数均有固定复评时展示。
    comparisons = {
        'lunar': ('ObsRMS',),
        'walker': ('RewardRMS',),
        'human': ('ObsRMS', 'ObsRMS_LR4e-5', 'ObsRMS_AdaptiveKL'),
        'grid': ('Count',),
        'sea': ('CNN84',),
        'shift': ('LinearLR', 'SB3'),
    }
    budgets = {}
    for env, variants in comparisons.items():
        methods = group(runs, env)
        baseline = {r['seed']: len(r['y']) for r in methods['P4']}
        assert len(set(baseline.values())) == 1
        for name in variants:
            sizes = {r['seed']: len(r['y']) for r in methods[name]}
            if env == 'sea' and name == 'CNN84':
                assert set(sizes) in ({0,1,2}, {0,1,2,3,4}) and set(sizes.values()) == set(baseline.values())
                sizes = {s:sizes[s] for s in baseline}
            assert sizes == baseline, (env, name)
        budgets[env] = f"{next(iter(baseline.values())) * 2048:,}"

    protocols = records(DATA/'score_protocols.csv')
    recipes = {r['实现与场景']: r for r in records(DATA/'recipes.csv')}

    def values(key):
        r = recipes[key]
        return [r['N × T'], r['小批量'] + ' × ' + r['遍历或重复'].split()[0],
                r['LR'], r['γ'] + ' / ' + r['λ'], r['clip'] + ' / ' + r['熵']]

    rows = [['六项任务', '[P4](data/hyperparameters.csv)', *values('FreeRL P4')]]
    rows.append(['六项任务', '[P4 + VecEnv](#vecenv-results)', '8 × 256', *values('FreeRL P4')[1:]])
    for task, source, name, recipe in PUBLIC:
        # pdarl 的两个分数共用论文表 3，配置只需要展示一次。
        urls = {(r['parameter_source'], r['evidence']) for r in protocols
                if r['task'] == task and r['library'] == source}
        (url, basis), = urls
        if recipe:
            args = values(recipe)
            if name == 'CleanRL JAX':
                args[2] += ' 退火'
        elif name == 'SB3 社区':
            args = ['? × 1024', '64 × 4', '?', '0.999 / 0.98', '? / 0.01']
        elif name == 'pdarl':
            args = ['?', '64 × ?', '3e−4 衰减', '0.99 / 0.95', '0.2 / 0']
        elif name == 'SB3 · DMGT 基线':
            args = ['?', '?', 'SB3 默认', '? / ?', '? / ?']
        elif name == 'PPO-LSTM':
            args = ['1 × 2048', '? × 4', '3e−4', '0.99 / 0.95', '0.2 / 0.01']
        else:
            raise ValueError(source)
        rows.append([task, f'[{name}]({url})<br>{basis}', *args])

    params = table(['任务', '实现与依据', '环境数 × 采样步', '小批量 × 轮数', '学习率',
                    'γ / λ', 'clip / 熵系数'], rows)
    return budgets, params


def contrasts(runs):
    budgets, params = _settings(runs)
    implementations = table(
        ['任务', 'P4 每种子步数', 'P4 输入与动作', 'P4 变体的改动', '公开实现的差异'],
        [
            ['LunarLander-v3', budgets['lunar'], '8 维状态，4 个离散动作',
             'ObsRMS 只改输入', '社区 SB3 使用 MlpPolicy，未列层宽。只对一个模型做 20 回合确定性评估'],
            ['BipedalWalker-v3', budgets['walker'], '24 维状态，4 维高斯动作经 tanh 执行',
             'ObsRMS 只改观测，RewardRMS 只改学习奖励', 'SB3 用 MlpPolicy，并行采样 32 个环境。模型卡未列动作变换细节'],
            ['Humanoid-v5', budgets['human'], '348 维状态，17 维高斯动作经 tanh 执行',
             '先加 ObsRMS，再分别比较固定小 LR 和 AdaptiveKL',
             'pdarl 用 64/64 Tanh、价值系数 0.25。SLM-Lab 的策略与价值网络分开，用 Tanh、AdamW'],
            ['MultiRoom-N6', budgets['grid'], '984 维局部独热码和朝向，7 个动作',
             'Count 只增加访问内奖，策略仍看当前观测',
             'DMGT 论文的从零基线用 SB3 默认网络。另一个 PPO-LSTM 项目用 CNN + LSTM，入口默认隐层 256、序列上限 128'],
            ['Seaquest-v5', budgets['sea'], '4 × 84 × 84 灰度帧展平，18 个动作',
             '[CNN84](components/seaquest_cnn.py) 用两套独立卷积，通道 16/32/32，保留 128/128 头',
             'CleanRL 的共享卷积通道为 32/64/64，再接 512 维共享层，最后分两头'],
            ['DistShift1 → 2', budgets['shift'], '984 维局部独热码和朝向，7 个动作',
             'LinearLR 只改学习率日程',
             '[SB3 2.8.0](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) 用 64/64 Tanh。观测、预算、种子与冻结换图协议一致'],
        ])
    switches = table(
        ['任务与检查项', 'P4', 'P4 加一项或组合', '对应公开设置'],
        [
            ['六项任务 · 采样', '单环境连续采 2,048 步', '[VecEnv](#vecenv-results) 用 8 个进程各采 256 步，各自计算 GAE，共用一套网络',
             'CleanRL JAX 的 Seaquest 配方使用 EnvPool，每批 8 × 128 步，编码器与预处理也不同'],
            ['LunarLander · 观测', '原始状态', 'ObsRMS', 'SB3 社区卡没有说明是否做观测归一化'],
            ['Walker · 归一化', '观测、奖励都关闭', '分别单开 ObsRMS 或 RewardRMS',
             'SB3 模型卡列出 norm_obs=True、norm_reward=False。训练期的全部包装未核实'],
            ['Humanoid · 归一化', '三项均关闭', '只开 ObsRMS，价值目标仍用原尺度',
             'SLM-Lab 同时归一化观测、奖励与价值目标，还用正交初始化'],
            ['Humanoid · 策略 LR', '固定 3e−4', '在 ObsRMS 上固定 4e−5，或从 3e−4 起按 KL 调节。价值 LR 均为 3e−4',
             'pdarl 用学习率衰减。SLM-Lab 列出 3e−4，未确认使用 KL 调节'],
            ['MultiRoom · 探索', '仅外奖', 'Count 加 0.05/√N，按回合清空访问次数',
             'SB3 从零基线无示范，PPO-LSTM 基线无内奖。后者的 [RIDE 和 Novelty](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results) 另改探索信号'],
            ['Seaquest · 输入与优化', '像素除 255，整批标准化优势', 'CNN84 保留两项设置',
             'CleanRL 同样除 255，按小批标准化优势，正交初始化并退火 LR'],
            ['Seaquest · reward_clip', '关闭，保留原分', 'CNN84 仍关闭',
             '开启。对动作重复后的合计奖励取符号，+20 和 +100 都用 +1 学习，原始游戏分照常记录'],
            ['Seaquest · episodic_life', '掉命后若游戏继续，GAE 跨生命', 'CNN84 仍按整局',
             '开启。掉命处训练段结束，切断 GAE 和下一状态估值。整局分数可跨生命累计'],
            ['DistShift · 更新', '固定 LR，整批标准化优势', 'LinearLR 同步线性降低策略与价值 LR',
             'SB3 复跑用固定 LR、正交初始化和小批优势标准化'],
        ])
    return '\n\n'.join([
        '### 参数对比　每次用多少样本、怎样更新',
        '首行是六项任务共用的 [P4 设置](PPO2.py)。变体只改后文标出的项目。读公开成绩时，先看表中参数的依据。模型卡与发布配置对应特定模型或实验，脚本默认值只能说明复现起点。问号表示来源未明确或无法核对。',
        params,
        'MultiRoom 的[训练入口](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/training/train.py#L337-L352)传入 ppo_batch_size，默认值 64。[模型构造器](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/models/ppo_lstm.py#L321-L343)接收的却是 ppo_minibatch_size，默认每批 4 条序列。无法从这两个默认值确定公开基线实际批量。',
        '### 实现对比　策略看见什么、如何选择动作',
        'P4 的策略和价值网络各有两层 128 单元的 ReLU 隐层，用 Adam 优化。表中把相同训练预算下的变体和 P4 放在一起。Seaquest 的共同预算指 FreeRL 各训练种子分别采样 5,001,216 步，第三方沿用公开预算。',
        implementations,
        '### Trick 对比　哪些开关能单独解释差异',
        switches,
        '例如，Seaquest 的两组 P4 只对照了编码器，无法从这组实验推断奖励裁剪或掉命切段的收益。两个开关分别改变奖励大小和回报传播边界，详见 [EnvPool 实现](https://github.com/sail-sg/envpool/blob/v0.6.4/envpool/atari/atari_env.h#L170-L224)、[整局计分](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L186-L222)和 [GAE](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L309-L328)。',
    ])
