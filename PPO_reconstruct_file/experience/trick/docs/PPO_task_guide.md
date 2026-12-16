# PPO 按任务选参数与实现细节

这份指南解释实现细节与调参原理。各环境的实验结果、预算、方案选择和后续计划统一维护在[研究报告](../README.md)中。也可以直接[按预算和训练种子查看曲线](../index.html#explore)。

## 1　先确定要比较的读数

- [三种回报](../README.md#sec05)分别回答末次表现、训练尾段稳定性和最终权重的跨场景表现。推荐优先看固定复评，再检查配对差、种子数和波动。
- [配对实验](../README.md#sec07)分开比较相对 P4 的总变化和在已有配置上加一项的变化。所有候选均未超过 P4 时，最优 Trick 组合写“无”。
- [按任务选配置](../README.md#sec08)区分实验支持和待验证假设。反复用同一批种子调参，会高估选中配置的表现，见 [Eimer 等，ICML 2023](https://proceedings.mlr.press/v202/eimer23a.html)。

## 2　哪些算法能少调参，公开成绩是多少

没有查到一套 PPO 配置在所列全部任务和相同预算上都稳定领先。选择时先确定是否允许更换算法、增加模拟与训练成本。

| 方案 | 减少了什么调参工作 | 仍需决定什么 |
|---|---|---|
| [DreamerV3](https://arxiv.org/abs/2301.04104) | 在超过 150 个任务上研究固定学习超参数，覆盖图像、向量、连续和离散动作 | 环境接口、帧跳、训练比率、模型规模和硬件预算。训练世界模型和想象轨迹有额外成本 |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) | 针对连续控制使用统一设计，按回合长度设折扣 | 规划预算、动作缩放、任务时长。原版不直接适配离散 MiniGrid 和 Atari |
| [MR.Q](https://openreview.net/forum?id=R1hIXdST22) | 可作跨任务的无模型对照 | 需要另一套表征学习、回放与价值学习流程 |
| [PPO + KL 自适应](https://skrl.readthedocs.io/en/latest/api/resources/schedulers/kl_adaptive.html) | 根据相邻新旧策略的变化调整学习率 | 仍有 KL 目标、上下限、更新频率。无法替代探索和正确的任务目标 |
| [RPO](https://docs.cleanrl.dev/rl-algorithms/rpo/) | 连续动作更新时扰动策略均值，改动小 | 新增扰动强度。CleanRL 还特别列出需要从 0.5 降到 0.01 的任务 |
| [PBT](https://arxiv.org/abs/1711.09846) | 并行训练期间搜索及继承超参数 | 仍需搜索范围、选择准则、独立验证和计算预算。交换权重的六个成员合起来是一次系统训练 |

[PB2](https://arxiv.org/abs/2002.02518) 用已有试验结果指导种群中的超参数搜索，[Ray 提供 PPO 示例](https://docs.ray.io/en/latest/tune/examples/includes/pb2_ppo_example.html)。[STAC](https://arxiv.org/abs/2002.12928) 用元梯度在线调整可微超参数，改动涉及训练过程和额外目标。若目的是先减少手调，建议先记录 KL，再单独测试有上下限的自适应学习率。若目的是研究六个策略联合训练，PBT 或 PB2 可作为对照，多个独立种群才构成多次重复实验。

### 公开数值必须带着版本和训练预算读

下表为论文报告的平均回报或游戏分数。方括号是该文给出的 95% bootstrap 置信区间，空项表示表中没有可用对照。

| 环境 | 预算 | DreamerV3 | PPO | TD-MPC2 | 来源 |
|---|---|---:|---:|---:|---|
| Humanoid-v5 | 100 万步，5 种子 | **2,568 [1,771, 3,249]** | — | 383 | [NASDAQ 预印本表 13](https://arxiv.org/pdf/2606.21297#page=28) |
| Humanoid-v4 | 100 万步，10 种子 | 4,217 [2,791, 5,481] | 477 | 6,071 | [MR.Q 表 4](https://proceedings.iclr.cc/paper_files/paper/2025/file/cf6501108fced72ee5c47e2151c4e153-Paper-Conference.pdf#page=29) |
| Walker2d-v4 | 同上 | 4,519 | 2,487 | 3,008 | [MR.Q 表 4](https://openreview.net/pdf?id=R1hIXdST22#page=29) |
| Walker2d-v5 | 100 万步，5 种子 | 3,021 | — | 980 | [NASDAQ 表 13](https://arxiv.org/pdf/2606.21297#page=28) |
| Seaquest | 250 万次决策，1,000 万原始帧 | 3,416 | 250 | — | [MR.Q 表 7](https://proceedings.iclr.cc/paper_files/paper/2025/file/cf6501108fced72ee5c47e2151c4e153-Paper-Conference.pdf#page=34)，DreamerV3 引用作者数据 |

**Seaquest 的对照影响结论。** 从 DreamerV3 作者的 [DreamerV3 曲线](https://github.com/danijar/dreamerv3/blob/main/scores/atari57-dreamerv3.json.gz)和 [PPO 固定参数曲线](https://github.com/danijar/dreamerv3/blob/main/scores/atari57-ppo_fixhp.json.gz)中筛选 `task=atari_seaquest`、`xs=10000000`，各有 5 条曲线。对应均值 ± 样本标准差分别是 **3,416.78 ± 1,115.04** 和 **1,137.73 ± 339.02**。用这组 PPO 算约为 3.0 倍，用 MR.Q 的默认 SB3 PPO 算约为 13.7 倍。二者都不能当成相对FreeRL  P4 的倍率。

**Humanoid 的可比边界。** 第 488 次更新附近的 50 次在线评估涉及 50 份权重，不能代替该时点的固定复评。种子集合变化还可能改变趋势。见[三种子与五种子对照](../README.md#human-budget)及[预印本评估协议](https://arxiv.org/pdf/2606.21297#page=16)。

Walker2d 是 MuJoCo 任务，FreeRL  BipedalWalker 是 Box2D 任务。未核实原版 DreamerV3 在同版本、同协议的 BipedalWalker-v3、LunarLander-v3、标准 MultiRoom-N4/N6、DistShift1→2、指定的 Humanoid 动力学分布外测试、HandManipulateBlockDense、事件队列及历史订单回放成绩。未核实的项不能填零。

## 3　按任务决定调参顺序

基础对照来自 [config.py](../../../config.py) 和 [PPO2.py](../../../PPO2.py)。两套 128×128 的独立 ReLU 网络，Actor 与 Critic 在同一个 Adam 中分参数组，学习率均为 3×10⁻⁴，γ=0.99，λ=0.95，clip=0.2，价值 MSE 权重 1，熵权重 0。每次采 2,048 步，整批标准化优势，重排 6 轮，每批 256 条，共 48 次 optimizer.step。两网分别裁梯度范数到 0.5。训练进程数和每个策略同时采样的环境数是两个参数。

| 遇到的任务特征 | 优先看什么 | 从 P4 出发的最小试验 |
|---|---|---|
| 数值观测且量纲不同，如 Humanoid | 输入分位数、极端值、首层激活、动作贴边率 | 先只开 ObsRMS。固定归一化后再对比初始 σ=1、0.5，必要时补 0.135 |
| 数值观测、离散动作，如 LunarLander | 学习前半段回报和最终失败回合 | ObsRMS 和 RewardRMS 分别比较，再检验组合。离散策略没有高斯 std |
| 已能稳定行走的 Walker | 同预算下偶发低回报、均值和最差种子 | 保持 P4，先用新种子验证。优先观察发散前的 KL 和梯度，不盲加熵 |
| N6 训练几乎全零 | 首次到达目标的步数、开门数、最远房间、评估成功率 | 对照已有两种计数实验，再检查记忆。得到学习信号后试 λ=0.95/0.99 |
| 像素决策 Seaquest | 每次决策对应几帧，预处理后图像能否辨别目标 | 固定 4×84×84，已有 MLP 和 CNN 对照。下一步单测奖励裁剪、熵和学习率。核查 ALE 内置跳帧，避免重复跳帧 |
| 部分可观测、记忆不足 | 同一观测是否需要因历史不同而采取不同动作 | 先堆帧或加短历史，再试 GRU/LSTM。需按连续片段更新并正确重建隐藏状态 |
| DistShift 或 Humanoid 动力学变化 | 训练内与新地图、新质量/摩擦下的差距 | 保持同一模型，冻结归一化再评估。只在训练时比较随机化范围，不在测试集调参 |
| 精细操作、持续控制 | 关节尺度、初期饱和、超时和真实终止 | 优先校准动作尺度和初始 σ。只因采样上限结束时保留末状态价值 |
| 非等间隔事件 | 评价目标按事件还是物理时间 | 按时间折扣时可用 γₜ=exp(−κΔt)，同时处理区间奖励。按事件计分时可固定 γ |
| 每个完整周期终点给连续分数 | 同一场景不同轨迹的得分离散度，早期动作是否影响终点评价 | 先按完整自然周期采样，检验 γ=1 和较高 λ，详见第 7 节 |

### 三个可计算的调参起点

**1. γ 由目标决定。** 希望延迟 H 次决策后的回报仍有 p 权重，可以用 γ=p^(1/H) 设计候选值。例如 H=100、p=0.5，得到 0.99309。为了比较，可选 0.99 和 0.995。改变 γ 也会改变对早晚得分的偏好。若奖励时间固定且只有一笔终值，固定 γ 对起点目标只乘一个常数，但各时间步的估计尺度和方差仍会变化。

**2. λ 影响 GAE 直接传播与估计方差。** 在同一连续片段中，距当前 k 步的 TD 残差权重是 (γλ)^k。相距 100 步时，0.99×0.95 对应 0.217%，0.995×0.99 对应 22.17%。Critic 还能从中间状态传递价值，该数值不代表实际梯度或成功概率。训练从未到达目标时，提高这两个数不会创造终点奖励。[GAE 原文](https://arxiv.org/abs/1506.02438)

**3. σ 要结合动作变换。** P4 采样 u，执行 a=mid+half_range×tanh(u)，[Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) 每维范围为 [−0.4,0.4]。在独立、均值为零的理想化初始高斯下，单维动作超过量程 95% 的概率为 P(|u|>atanh(0.95))。至少一维接近边界的概率是 1−(1−p)^d。

| 初始 log_std | σ | 单维接近边界 | 17 维中至少一维接近边界 |
|---:|---:|---:|---:|
| 0 | 1 | 6.70% | 69.23% |
| −0.5 | 0.607 | 0.253% | 4.21% |
| −1 | 0.368 | 0.000064% | 0.00108% |

这里衡量的是 |tanh(u)|>0.95，和硬裁剪次数不同。实际均值随状态而变，需要用模型重测。σ=c/√d 只在零均值独立等方差时固定变换前的总二阶矩，不能保持每个关节的物理影响。[Andrychowicz 等第 5 页](https://arxiv.org/pdf/2006.05990#page=5) 在测试的四个候选中，五个控制任务有四个偏好 0.5。0.5 的 log_std 是 **−0.693**，并非 −0.5。

**实际开源配方也不统一。** [RL Zoo 的 Box2D 配置](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml#L86-L122) 中 BipedalWalker-v3 为 γ=0.999、λ=0.95、32×2048、熵 0，LunarLander-v3 为 γ=0.999、λ=0.98、16×1024、熵 0.01。[Humanoid-v4 配置](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml#L474-L494) 为 γ=0.95、λ=0.9、log_std_init=−2、ReLU、关闭正交初始化。Zoo 同时改变了网络、向量环境、归一化和更新频率，单独一个值不能解释其表现。

**还要分开总批量与连续轨迹长度。** 1×2,048 和 8×256 都收集 2,048 步，按 P4 参数都更新 48 个小批。后者可降低同一轨迹中相邻样本的相关性，同时让更多片段依赖段尾 Critic。并行环境仅在初始条件和轨迹足够多样时才可能降低估计方差。若 λ=0.95、γ=0.99，相距 256 步的残差权重约为 1.51×10⁻⁷，而 γ=1、λ=0.99 时有 7.63%。长程终点任务要特别留意切段。可参考 [Walker 的单环境、分段与多环境对照](../../walker/README.md)。

### 训练中该如何调整

| 观测到的模式 | 先排除 | 控制变量验证 |
|---|---|---|
| 第一轮第一小批更新前 ratio 偏离 1 | 动作存储、采样和重算所用状态、旧权重或分布不同 | 先修实现，各动作维 log_prob 求和后每条数据一个比率 |
| KL 和越界比例一起飙升，回报下降 | 记录开销和统计口径、极端奖励、初始动作尺度 | 先将学习率减半或减少更新轮数，二选一。后续再比较 KL 早停与自适应学习率 |
| KL 很小且没有进展 | 是否有非零优势、目标是否可达、动作映射是否有效 | 先解决无信号问题，有信号且梯度正常才尝试加大学习率 |
| 训练回报提高，确定性评估低 | 探索噪声、训练内奖混入日志、观测统计在测试时漂移 | 在相同初始条件下分别测随机和确定性策略，评估只算外部回报 |
| 价值误差大 | 先看目标的尺度及方差，目标方差接近零时解释方差不可靠 | 单测 RewardRMS 或价值目标变换，避免直接拿不同尺度的 MSE 比优劣 |

## 4　归一化到底做在哪里

| 位置 | FreeRL  P4 | DreamerV3 作者公开实现 | TD-MPC2 作者公开实现 |
|---|---|---|---|
| 数值输入 | 默认原值，消融分支可逐维运行均值和标准差 | 向量编码前可用 symlog，默认开启 | 向量经编码器，用 LayerNorm、Mish 和隐向量 SimNorm |
| 图像输入 | Seaquest 灰度除 255，4 帧展平 | 图像除 255 后减 0.5 | 像素除 255 后减 0.5 |
| 动作 | 连续高斯样本经 tanh 和物理范围映射，离散用分类分布 | 连续用 bounded_normal 和范围包装，离散 categorical 默认混入 1% 均匀分布 | 策略用 tanh 高斯和密度修正，规划器约束候选动作 |
| 奖励与价值 | 原始奖励，标量 V 的 MSE，消融可按折扣累计奖励的运行标准差缩放 | 奖励头和价值头使用 255 个 symexp 支撑点的 two-hot 预测 | 奖励与 Q 标签使用 symlog 与 two-hot 编码 |
| Actor 更新 | 整批优势标准化 | 用回报 5%–95% 分位间距的运行尺度缩放优势，尺度下限 1 | 按 Q 的 5%–95% 分位间距估计运行尺度，平衡策略目标与熵 |

核对入口包括 DreamerV3 的[默认配置](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/configs.yaml#L84-L107)、[编码器](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/rssm.py#L201-L215)、[动作包装](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/main.py#L227-L238)、[策略损失](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/agent.py#L367-L391)，以及 TD-MPC2 的[网络层](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/layers.py)、[动作与目标变换](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/math.py)、[运行尺度](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/scale.py)和[策略更新](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py#L198-L209)。这里比较公开代码的默认路径，不假定所有论文实验使用同一提交。

**已经实现的开关与待验证扩展**

- ObsRMS 用训练时的统计量逐维变换，同一次 rollout 直接保存已变换观测。训练更新统计，评估冻结，随模型保存。[主包装器](../../../PPO2_utils.py) 的 `normalize_obs` 是按声明上下界映射，遇到无限边界会跳过。它和[实验的 ObsRMS](../PPO2.py) 是不同逻辑。
- 连续策略的 `log_std_init` 默认 0。Std05、LogStdM1 和策略输出层小增益 ActorHead 已单测。Ortho 同时改隐藏层、输出层和偏置，不能单独判定某一项无效。
- AdaptiveKL 已测，KL 早停仍待验证。按一个完整更新计算平均 KL，和按小批连续调节的行为不同。初始目标 KL=0.01 只能作为搜索起点，需说明是完整动作联合分布还是每维平均。
- 仅在确认奖励尺度是问题时测试 symlog 价值预测。可令网络拟合 sign(y)×log(1+|y|)，为 GAE 取值时反变换回原尺度。非线性变换下，反变换后的条件均值通常有偏。逐步压缩原奖励还可能改变策略排序。

**不宜直接照搬的部分**

- 两次缩放可能相互抵消。对整批 A 先统一除以正数 c，再做 (A−mean)/std，忽略 ε 时与直接标准化完全相同。若试分位数缩放，应明确替代哪一步，或作用于不同目标。[NeurIPS 2023 的 PPO 移植消融](https://proceedings.neurips.cc/paper_files/paper/2023/file/04f61ec02d1b3a025a59d978269ce437-Paper-Conference.pdf#page=7) 支持优先在未裁剪、大尺度差异任务检验，DMC 整体退步，two-hot 没显示普适收益。
- SimNorm 约束潜在表示。LayerNorm、RMSNorm、SimNorm、奖励缩放、优势标准化解决不同问题。小 MLP 不需要全部开启。离散 Unimix 若使用，采样、旧新 log_prob 和熵均应来自实际混合分布。
- [TD-MPC2 折扣规则](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py#L53-L65) 配合[默认参数](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/config.yaml#L25-L27) 得到 γ=clip(1−5/T,0.95,0.995)。T=120 会得到 0.9583，跨 119 步仅保留约 0.63% 的折扣权重，不宜直接用于 N6。
- Dreamer 的想象轨迹、TD-MPC2 的回放数据、MPC 规划动作、多个 Q 取最小值涉及不同的采样或估计目标。直接拼进 PPO rollout 会破坏原来的行为分布或价值目标。
- P4 用相同可逆 tanh 及固定仿射变换时，新旧动作密度的雅可比在比率中抵消，保存原始高斯样本即可。绝对 log_prob 和执行动作的熵仍须处理变换。[PPO2.py](../../../PPO2.py) 计算的是原始高斯熵，各维求和再对批次平均。当前熵系数为 0，若开启则应明确想鼓励哪种熵。


## 5　37 项究竟有哪些，哪些值得直接放进原 PPO

[ICLR Blog Track 原文](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)按复现 OpenAI Baselines 的目的整理了 13+9+9+5+1 项。下面把各组连续编号，方便和FreeRL 代码对照。原文还讨论了四个额外选项，包括 clip 范围退火、并行梯度更新、提前停止和无效动作屏蔽。

| 编号与场景 | 原文覆盖的实现选择 | FreeRL  P4 及建议 |
|---|---|---|
| 1–4 通用 | ①向量环境采样　②正交权重与常数偏置　③Adam 的 ε　④学习率退火 | 单环境、框架默认初始化和 Adam ε、固定学习率。Ortho 与 LinearLR 已单测。AdamEps 已单测 ε=10⁻⁵ |
| 5–8 通用 | ⑤GAE　⑥多轮小批更新　⑦优势标准化　⑧裁剪的策略目标 | 均有。P4 每个 rollout 标准化一次，部分框架按小批做。比较时固定这个差异 |
| 9–13 通用 | ⑨价值损失裁剪　⑩总损失与熵项　⑪全局梯度范数裁剪　⑫训练诊断量　⑬策略与价值共享或独立 MLP | 无价值裁剪，熵权重为 0，两个网络独立且分别裁梯度。优先补第 12 项。比较价值系数前确认 MSE 是否另乘 1/2 |
| 14–18 Atari | 14 随机空操作开局　15 跳帧并对末两帧逐像素取最大　16 丢一条命作训练边界　17 需要时按 FIRE 启动　18 灰度缩放 | [环境入口](../../benchmark/benchmark_envs.py) 已做灰度缩放，跳帧沿用环境。需要复现论文时逐项对齐包装器，明确评估时按整局计分 |
| 19–22 Atari | 19 按符号裁奖励　20 堆帧　21 策略和价值共用 Nature CNN　22 像素缩放至 [0,1] | 有 20、22。优先检验 21。裁剪会丢掉奖励大小信息，记录原始分数 |
| 23–27 连续动作 | 23 高斯策略　24 与状态无关的可学 log_std　25 动作各维条件独立　26 策略价值网络分开　27 动作越界处理与存储 | 前四项都有。原版示例执行 clip 并存原始动作，P4 执行 tanh 映射并存原始动作 |
| 28–31 连续动作 | 28 观测标准化　29 观测裁剪　30 奖励缩放　31 奖励裁剪 | [实验开关](../trick_config.py) 的 ObsRMS 合并 28、29，RewardRMS 合并 30、31。两者均裁至 ±10，已有成绩不能分离出裁剪的贡献 |
| 32–36 LSTM | 32 循环层初始化　33 隐状态与记忆初值置零　34 回合结束重置　35 小批内保留时间顺序　36 训练时从正确的段首状态重建 | 目前为前馈模型。N6 若加 LSTM，需连同采样缓冲和小批组织一起改 |
| 37 MultiDiscrete | 37 每个离散子动作一个分布，条件独立时相加 log_prob | 单个 Discrete 已够用。涉及多资产联合约束时，先确认独立选取后能否得到合法动作 |

### 真实采用情况能说明多少

下表按公开默认值、公开示例或论文实验分别列证据。不同实现可能有共同来源，不能当作独立消融。没有公开的全行业使用比例，仓库星数也不能证明公司内部统一采用。

| 公开证据 | 可以确认的做法 | 对本项目的启发 |
|---|---|---|
| [OpenAI Baselines PPO2](https://github.com/openai/baselines/blob/master/baselines/ppo2/model.py#L68-L146) | 优势标准化、策略与价值双裁剪、Adam ε=10⁻⁵、可裁梯度、记录 KL 和越界比例 | 日志可直接借鉴。价值裁剪需要关注回报尺度 |
| [CleanRL 连续控制示例](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) | 观测与奖励处理、正交初始化、小策略头、学习率退火、小批标准化、可选 KL 早停 | 可将动作头增益和其他层初始化拆开测 |
| [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) | 默认优势标准化和梯度裁剪，价值裁剪、目标 KL 和 gSDE 默认关闭。VecNormalize 另行包装 | 区分算法默认和单个环境的训练配方 |
| [RSL-RL 机器人控制](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py#L231-L253) | 自适应模式下 KL 高于目标两倍时学习率除以 1.5，大于 0 且低于目标一半时乘 1.5，并设上下限 | 属于步长控制。小批调节频率、解析 KL 和采样估计都影响结果 |
| [上海人工智能实验室 OpenDILab DI-engine](https://github.com/opendilab/DI-engine/blob/main/ding/policy/ppo.py#L44-L96) | PPOPolicy 的 γ=0.99、λ=0.95、clip=0.2，启用优势和价值归一化，熵系数 0 | 价值归一化与FreeRL  RewardRMS 要分清 |
| [百度 PARL 的 Paddle PPO](https://github.com/PaddlePaddle/PARL/blob/develop/parl/algorithms/paddle/ppo.py#L23-L73) | 默认优势标准化，Adam ε=10⁻⁵，梯度上限 0.5，clip=0.1，熵系数 0.01 | 国内实现对 clip、熵也有分歧 |
| [Tianshou PPO](https://tianshou.org/en/stable/03_api/algorithm/modelfree/ppo.html) | γ=0.99、λ=0.95、clip=0.2，优势标准化，价值裁剪和回报缩放默认关闭 | 支持把尺度处理拆成独立开关 |
| [ElegantRL](https://github.com/AI4Finance-Foundation/ElegantRL/blob/master/elegantrl/agents/AgentPPO.py#L305-L344) | 连续动作高斯采样、执行 tanh、可学 log_std | P4 的动作处理有同类实现 |
| [OpenAI InstructGPT](https://arxiv.org/pdf/2203.02155#page=42) 与 [Hugging Face TRL v0.24](https://huggingface.co/docs/trl/v0.24.0/ppo_trainer#trl.PPOConfig) | 序列 PPO 可用 γ=1，clip=0.2。TRL 该版 λ=0.95 | [参考模型 KL](https://arxiv.org/pdf/2203.02155#page=9) 锚定已有模型，原 PPO 的新旧策略 KL 监视单次更新，分母和用途不同 |
| [verl 训练配置](https://github.com/verl-project/verl/blob/main/verl/trainer/config/ppo_trainer.yaml#L99-L135) 与 [DeepSeekMath GRPO](https://arxiv.org/abs/2402.03300) | verl 的 GAE 配置用 γ=λ=1。GRPO 从同一问题的多个答案构造相对优势，保留比率裁剪 | 可借同场景对照的设计。大模型使用的折扣、KL 和组内标准化不能直接推给物理控制 |

**综合判定**　跨实现反复出现的做法有 GAE、小批多轮更新、比率裁剪、优势标准化和梯度控制。P4 都已具备。初始标准差有专门控制实验支持试 0.5。ReLU 换 Tanh、价值裁剪、统一熵系数、线性学习率衰减和统一奖励归一化，现有证据不足以一律启用。[Implementation Matters](https://arxiv.org/abs/2005.12729) 也表明要把实现选择与算法本身的收益分开比较。

### 原 PPO 最值得加的东西

**先检查现有正确性。** 对真实终止，TD 不加后继价值。对外部时间截断，[采样和 GAE](../../../PPO2.py) 先在训练奖励中加入一次 γV(截断前末观测)，再把 mask_1 清零，mask_2 阻断跨回合递推。普通 rollout 结束且回合未结束时照常 bootstrap。任务本身规定到期结算的有限时域应提供剩余时间并在到期终止。[Gymnasium 时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

**先增加不改变梯度的诊断。** 在第一次更新前核查 ratio≈1。定义 d=logπ_new(a|s)−logπ_old(a|s)，连续动作先把各维 log_prob 求和，再对样本取均值。建议记录以下指标。

- `approx_kl = mean(expm1(d) - d)`，用旧策略样本估计 KL(旧‖新)。支持集一致时成立。能解析计算时可并排记录。
- `clipfrac = mean(abs(exp(d) - 1) > ε)`，表示比率超出区间的比例。是否实际裁掉目标还与优势正负有关。
- `explained_variance = 1 - Var(y-V)/Var(y)`，其中 y 为固定的回报目标。分母近零时标为无效。分开记录 P、V 裁剪前梯度范数。
- 连续动作记录每维 σ、执行动作的近边界比例，离散动作记录熵和最大动作概率。训练外部回报、内在奖励和评估外部回报分列。
- 每轮记录按样本加权的平均指标，需要控制整轮策略漂移时，再用最终参数对旧批次复算一次。训练中不同小批的 KL 对应多份权重。

**保持单因素对照。** ObsRMS、初始 log_std、策略头增益等开关见[消融配置](../trick_config.py)。每次只动一个因素，保留基线。

## 6　MultiRoom-N6 有成功的 PPO 吗

**有加入探索机制的 PPO 成功案例。** 未找到足以说明原始外部奖励配普通前馈 PPO 可以稳定解决同版 N6 的多种子证据。[MiniGrid 的环境定义](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/)为失败得 0，成功得 1−0.9×已用步数/最大步数。因此平均回报同时受完成率和用时影响。

| 证据 | PPO 或仅外奖 | 加探索后的结果 | 解读 |
|---|---|---|---|
| [Hwang 等图 5](https://openreview.net/pdf/e64d1e1e3fd73cb92bb36ce63a2ff13f4e47ae02.pdf#page=9) 和[附录 C.3](https://openreview.net/pdf/e64d1e1e3fd73cb92bb36ce63a2ff13f4e47ae02.pdf#page=11) | PPO 接近 0 | 不遗忘的 PPO + Count 训练后段外部回报约 0.6 | 作者报告近似值，3 次试验、每次 1,000 万步。不能解释成 60% 成功率，也没有复用我们的固定测试种子 |
| [《计算机工程》表 2](https://www.ecice06.com/CN/Y2023/V49/I7/118) | E-Only 最终为 0 | Count 最终 0.629，RND 为 0 | 作为不同内在奖励的旁证，不将底层实现算作已核实的 P4 复现 |
| [Stanford CS238 / AA228 课程项目及开源代码](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results) | CNN + PPO-LSTM 基线为 0 | 加 RIDE 为 0.60，物体新颖性奖励为 0.57 | 项目自报的最终平均回报，证据强度低于多种子论文。可借鉴其抑制原地旋转刷分的做法 |

### 同样叫 Count，为什么不能直接对比分数

[Count 的采样逻辑](../PPO2.py)对下一观测的局部独热编码和朝向取字节作为键，每次给 0.05/√N，遇到 done 清空计数。假设某个画面在每回合首次出现，一共出现过 100 回。当前做法在第 100 回仍给 0.05。CountGlobal 跨回合保留计数时，同一画面第 100 次只给 0.005，新画面仍给 0.05。跨回合计数会逐渐降低反复访问熟悉画面的吸引力，但相同局部画面也可能来自不同房间，过度泛化会产生反效果。

论文对观测做哈希并跨回合保留访问次数。计数的衰减系数为 1 时不遗忘，取 0.999 时效果很差。它和 PPO 计算回报的 γ 是两个参数。论文还有学习率 10⁻⁴、clip 0.1、4 轮更新、熵系数 0.001 等差异，不能用一个计数差异解释全部结果。

FreeRL 每种子 3,000,320 步。Count 在 seed 0、1、2 的**首次在线评估成功**分别出现在第 102、69、1,227 次更新，合计在线成功 1+4+2 次。最终复评只有训练 seed 1 在测试 seed 91014 成功，回报 0.55。训练时随机采样和评估时确定性选动作还会造成差异。

[固定其他参数后比较 Count 与 CountGlobal](../README.md#room-eval)，两者都没能稳定通过六个房间。后续按房间覆盖、首次成功步数、开门数、重复转向等指标定位瓶颈。隐藏场景信息只用于诊断。

<a id="terminal-score"></a>

## 7　只有期末夏普时，优先解决哪件事

**先判断同一段市场里，策略能否让分数产生可区分的变化。** 冻结一个旧策略和一个时间窗口，固定初始持仓、成本、成交规则，独立采样几条完整轨迹。比较同窗口内的分数差、实际成交差、换手与成本。分数几乎相同时，先排查动作到交易的映射、取整、仓位约束和奖励算法。每条轨迹都有不同评分时，重点通常在于估计哪些动作贡献了期末分数。这里只讨论仿真实验的目标设计。

### 建立保留终点原分的对照

- 明确净超额收益的定义、年化常数、样本标准差分母、费用、滑点、零持仓及方差过小的处理。最终测试和训练终值共用一个函数。状态提供持仓、剩余期限、可得的收益样本数、运行均值和离差平方和等，禁止引入未来收益。
- 以完整 250 步为一个任务时，第 250 步到期结算，按真实终止处理。若只是数据加载器切段且任务还会继续，保留 bootstrap。以每次 8 条完整轨迹为例，一批 2,000 步，两组用同样的批量，合理安排小批大小。也可以一次只采一条环境，顺次收满多条轨迹后再更新。
- 目标只看终点且不考虑时间折扣时，优先用 γ=1。先比较 λ=0.95、0.99、1。完整终止轨迹上 λ=1 对应蒙特卡洛回报减状态基线，可能有更高方差。若 rollout 在中间断开，λ=1 仍需要段尾估值。
- 第 1 次动作到第 250 次奖励，中间相差 249 次折扣。γ=0.99、λ=0.95 时，终点奖励的折扣权重为 8.19%，最后一项 TD 残差在首个 GAE 中的直接权重约 0.000023%。这不包含 Critic 借助其他 TD 残差传递的信息。

### 已知评分公式时，用可验算的中间反馈

设 S_T 为原始终点评分，原来只有 r_T=S_T。用当时已知的数据给每个时刻定义势函数 Φ_t。取 Φ_0=Φ_T=0，中间时刻可用截至当时的夏普，样本不足时先置零或平滑，不能用全周期统计量。若提前终止，实际终止处也将势置零。

`r′_t = r_t + γ Φ_t − Φ_(t−1)`

γ=1 时中间奖励等于相邻势之差，终点给 **S_T−Φ_(T−1)**。举一个仅用于验算的例子，前四个势为 0.2、0.5、0.4、1.2，终点得 1.8。逐步奖励为 0.2、0.3、−0.1、0.8、0.6，和恰好是 1.8。最后一步再次发放完整的 1.8 会重复计算。

当 γ=0.99 时，直接把这五个差分折扣相加得到 1.75159，原始终值的折扣回报为 0.99⁴×1.8=1.72907。使用上式且两个边界势为零，所有中间势在折扣求和后相消，回到 1.72907。逐步裁剪奖励或按时变尺度缩放会破坏这个精确等式。[Ng 等的势函数奖励塑形](https://aima.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)与 [Moody 等的 differential Sharpe](https://pubmed.ncbi.nlm.nih.gov/18249919/)也应分开，后者不能直接视作严格等价的期末夏普差分。

**这一步不保证提升。** 若新 Critic 已满足 V′(s)=V(s)−Φ(s)，代入 δ′=r′+γV′(s′)−V′(s) 后会得到原来的 δ，GAE 也相同。它可能帮助有限数据下的估值与训练初期学习，也可能放大前几期的噪声。先对每条轨迹核对总分，再用留出数据检验改动。

### 哪些方法真正增加探索

| 情况 | 优先做法 | 要避免的问题 |
|---|---|---|
| 同一价格窗口可重放，行情差异盖过了动作差异 | 同一旧策略在相同场景生成 K 条独立轨迹。试 [RLOO](https://arxiv.org/abs/2402.14740) 式基线，轨迹 i 的分数减去其他 K−1 条的均值 | 这是降方差方法。组内再除标准差会改变不同窗口的相对权重。不能把六套不同旧策略直接拼进同一份普通 PPO 数据 |
| 连续动作逐步独立采样导致频繁反向交易 | 先检查动作定义与 σ，然后对照 [gSDE](https://arxiv.org/abs/2005.05719) 或降低决策频率。可比较每步和每 4、16 步重采样探索噪声 | 这是待测假设。gSDE 的公开实验证据主要来自连续控制。使用与采样一致的策略分布和 log_prob，避免执行时额外叠加未建模噪声 |
| 终点评分黑箱、轨迹足够多，早期贡献难定位 | 研究 [RUDDER](https://arxiv.org/abs/1806.07857) 一类用回报预测分配贡献的方法，保留终值残差校验 | 额外训练预测器，防止未来信息泄漏到策略及评价数据污染训练 |
| 大部分轨迹都给同一个零分 | 优先改善可达性、课程和有效行动探索 | 对历史行情做新颖性奖励容易奖励时间推进。若试计数，先证明被计数对象能被动作改变 |

不同时间窗口按时间顺序滚动验证。只用训练段拟合观测统计，在验证段选超参数，保留最终未用于选型的市场阶段。同一段行情上的多次采样不能当作多个独立行情。六条候选轨迹、六个训练种子和六个独立测试窗口是三个不同的样本单位。

## 8　下一轮对照

见主报告的[任务决策表与后续实验](../README.md#sec08)。进入正式复核前，预先固定训练种子、评估场景、交互预算、评估频率和主指标。改变采样或计算方式时，同时报告训练步数和墙钟时间。
