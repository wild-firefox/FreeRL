# 从环境特征选择 PPO 参数与训练技巧

[交互实验台](index.html#explore) · [向量化采样对照](#vecenv-results) · [复现指南](docs/REPRODUCE.md) · [早期实验记录](docs/EXPERIMENTS.md) · [调参调研](docs/PPO_task_guide.md)

<details>
<summary>目录导航与维护说明</summary>

| 目标 | 入口 |
| --- | --- |
| 查看或修改 PPO | [PPO2.py](PPO2.py) · [独立组件](components/) · [Trick 开关](trick_config.py) |
| 选择环境、种子与预算 | [实验配置](experiments/experiment_config.py) · [基础训练](train_tricks.py) · [专题训练](experiments/) |
| 查看实验结果 | [三种读数与方差](data/summary.csv) · [图表](figures/) · [批次分析脚本](analysis/) |
| 复核实现 | [测试](tests/) · [报告校验](report/check_report.py) |
| 维护报告 | [正文模板](report/chapters.md) · [复现模板](report/reproduction.md) · [构建脚本](report/build_report.py) |

README、docs/REPRODUCE.md 和 index.html 由脚本生成，修改正文时请编辑模板。原始训练日志与权重留在各专题的 logs 目录内，不随 Git 分发。打开本地的 [实验日志索引](logs/README.md) 可按批次查找。

</details>

哪些设置可以沿用，哪些要随环境变化？从 40 项任务的观测、动作和奖励出发，按能力与成本选出实验，再用同一批随机种子检验调参建议。

[01 环境总表](#sec01) · [02 最小集合与成本](#sec02) · [03 开源实现](#sec03) · [04 基线与假设](#sec04) · [05 实验设计](#sec05) · [06 同任务对比](#sec06) · [07 配对证据](#sec07) · [08 调参建议](#sec08) · [附录 A 成绩](#sec09) · [附录 B 诊断](#sec10)

[打开离线交互实验台](index.html#explore)　·　主表含 {{configs}} 个任务与配置组合，去重后 {{count}} 份训练记录完成复评，累计 {{hours}} 个进程小时。主表快照 {{at}}（香港时间）。

<a id="sec01"></a>

## 01　从观测、动作和奖励认识任务

考虑两个都拿到零分的策略。一个在六个房间里从未抵达出口，另一个在旧地图能走通、换了布局就掉进岩浆。前者先看能否探索到奖励，后者要分开测训练分布和未见地图。单一总难度不能告诉我们该调哪个参数。

### 环境总表

先看智能体能观察什么、能控制什么，再看得分如何产生、轨迹如何结束。下表收录 40 项环境或实验协议。可先比较连续控制的两个 Humanoid，再看 MiniGrid 和 Atari 的奖励。**表中的动作是送入环境的动作。** 原始环境观测与输入网络的特征有时不同，尤其是图像和网格。

{{task_math}}

{{math_notes}}

### 同名 Humanoid，策略到底在学什么

| 比较项 | [Gymnasium Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | [Isaac Gym Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/humanoid.py) |
|---|---|---|
| 仿真与控制 | MuJoCo，17 个动作，各在 [−0.4, 0.4] | PhysX，21 个动作，按电机能力和功率映射 |
| 观测 | 默认 348 维，包括惯性、速度、作用力和接触量 | 108 维，包括相对目标方向、关节信息、传感器和前一动作 |
| 得分重点 | 质心前进速度、健康存活，扣控制和接触成本 | 朝目标推进、存活、直立与朝向，扣动作、能耗和关节越限成本 |
| 什么时候结束 | 默认躯干高度离开 (1, 2)，外部上限 1,000 步 | 默认高度低于 0.8，摔倒步得 −1，回合长度配置为 1,000 |
| 训练配方 | P4 用 CPU 单环境采 2,048 步，VecEnv 对照为 8 × 256 步 | [任务默认](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/Humanoid.yaml)与[训练默认](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/train/HumanoidPPO.yaml)合计每批 4,096 × 32 步，面向并行仿真 |

本次训练采用左列。相近的动作目标可以用来提出类似假设，例如先检查输入量纲。两个环境的回报单位、状态和控制接口均不同，分数不能直接排名。**Humanoid-DR** 是在前者上增加质量、摩擦等动力学变化的自定义协议。冻结原策略换动力学测的是迁移，训练时就随机化还需单列训练预算。

### 把三个时间问题分开

![任务终止、外部截断与事件驱动决策的时间轴](figures/task_taxonomy.png)

| 独立问题 | 典型情况 | 对 PPO 的影响 |
|---|---|---|
| 任务是否有真正终点 | Walker2d 摔倒，或持续控制没有自然终点 | 真实终止后未来价值为零 |
| 为什么现在停止采样 | 外部 TimeLimit、采满一批，或任务本身有截止时间 | 外部截断保留末状态估值。有限时域任务若剩余时间影响最优动作，应把它纳入状态 |
| 何时允许下一次决策 | 固定时间步，或到达、故障、完成等事件触发 | 间隔变化时明确时间单位、积分奖励和折扣，例如 γ(Δt)=exp(−κΔt) |

图中前两行分别演示终止与外部截断，第三行改变决策间隔。Seaquest 的得分只在特定事件出现，控制仍按固定帧跳跃进行。事件稀少本身无法说明决策间隔可变。[终止与截断的处理](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

<details markdown="1">
<summary>查表 · 七种任务特征分别看什么信号</summary>

| 分类轴 | 怎么判断 | 优先检查 | 能区分原因的实验 |
|---|---|---|---|
| 动作 | 离散、连续、受限或混合 | 动作空间大小、各维幅度、合法性 | 离散分布熵或连续分量贴边率 |
| 观测 | 向量、图像、部分可观测 | 量纲、异常值、同一画面能否决定动作 | ObsRMS、帧堆叠、记忆模型分别对照 |
| 奖励 | 密集、稀疏、延迟终点分 | 首次正回报时间、尺度、各项贡献 | 探索奖励与价值缩放分开测 |
| 目标与时间限制 | 真实终止、有限时域、持续任务的外部截断 | 最后一步是否还有未来价值 | 终止与截断分别做单步检查 |
| 决策时钟 | 固定步长或事件驱动 | 每次决策相隔多久 | 可变时距时考虑 γ(Δt)=exp(−κΔt) |
| 随机性与迁移 | 训练域随机、执行噪声、跨地图或动力学变化 | 固定策略在原分布和新分布的差值 | 固定权重分别测试，不在测试地图调参 |
| 交互代价 | 模拟器、历史回放或真实系统 | 哪些状态可重置、有哪些反事实可观测 | 同时报告交互步数、实际时间和独立训练次数 |

</details>

<a id="sec02"></a>

## 02　从能力覆盖推导最小实验集合

把环境总表按要验证的能力重新归类。若两个任务只有难度或机器人形态不同，保留其中一个可能已经足够。若一个任务在测试时还要更换布局，单纯换一个训练种子就回答不了相同的问题。

{{coverage_plan}}

<details markdown="1">
<summary>核对选型 · 40 项任务 × 9 种能力的逐项矩阵</summary>

**●** 直接考察，**◐** 部分涉及或需要额外协议，**—** 未直接考察。只将实心圆计入最小集合。

{{matrix}}

![40 项任务的难度分项和能力覆盖](figures/candidates.png)

| 能力 | 可选代表 | 本阶段如何处理 |
|---|---|---|
| 基础连续优化、动态平衡和多关节协调 | Swimmer、HalfCheetah、Hopper、Walker2d、Ant、Humanoid | 以 Humanoid 为核心。保留 Walker 的实现验证记录 |
| 长期稀疏探索、局部观测、开门与子目标 | MiniGrid N2/N4/N6、3D 导航 | 以 N6 作为难例。若几乎没有外奖，先回到 N4 判断是否具备开门能力 |
| 像素特征、随机重复动作、长期资源管理 | Pong、Breakout、Seaquest | 以 Seaquest 同时考察视觉和资源决策 |
| 标准地图迁移 | DistShift、另划训练和测试拓扑的 MultiRoom | 独立增加 DistShift1 → 2 的冻结评估 |
| 动力学分布外泛化 | Humanoid-DR、定制机器人任务 | 须先留出质量、摩擦、重力范围。普通 Humanoid 成绩不能作证 |
| 精细接触、抓取和目标操作 | HandManipulateBlock、ShadowHand、AllegroKuka | 算力和专项投入高，暂缓 |
| 持续运动和外部时间截断 | HalfCheetah、Swimmer、持续操作协议 | 若研究问题涉及无健康终止，另加代表。本阶段可以省略 HalfCheetah |
| 可变决策间隔与时间外泛化 | Queue-SMDP、历史订单执行 | 核心任务未覆盖，单独设计评估与数据切分 |

</details>

<a id="cost"></a>

### 训练时间与任务难度如何一起看

**横轴是每个训练种子的分钟数，越靠左越省时间。纵轴是任务难度，越高表示本量表中的挑战越多。** 图中 8 个实测点、5 个假设区间和右侧 27 项未计时任务共同对应全部候选。没有计时的任务保留难度，不把缺失值填成零。

![40 个任务的单种子训练时间与难度，包括未计时任务](figures/time_difficulty.png)

同样是约 8 分钟，LunarLander 能检查低维控制和特征尺度，DistShift 能检查换图迁移。MultiRoom-N6 与 Humanoid 的难度相近，前者用时约一半，考察的却是稀疏探索。按这组预算，三项核心任务合计每种子约 {{core_minutes}} 分钟，Seaquest CNN 约占 {{sea_share}}。因此可以先在便宜的任务上检验优化和探索假设，把长训练留给确实需要像素输入的问题。 图中的时间按各自训练预算计算，不能解释成学会任务所需的时间。

图中 8 个点来自 FreeRL 在 Intel Core Ultra 9 275HX 上的单线程 CPU 训练，含每次更新后的在线评估。Seaquest 使用 P4 + CNN，其余使用 P4。CartPole 与 Pendulum 只补充计时。机器和软件版本见[附录 B](#sec10)。

难度是本研究使用的主观量表。每项 0、0.5、1、1.5、2 分，总分为五项之和。0 表示在当前协议下几乎不构成障碍，1 表示普通策略需要处理，2 表示核心瓶颈。控制看动作协调，探索看正奖励是否容易到达，观测看信息压缩与记忆，不确定性包括外界噪声和分布偏移，时序看长期决策与子目标。算力成本另列。

<a id="public-hardware"></a>

### 起步资源与公开用时

**优先列出能查到的纯 CPU 训练实例。** 对只有 GPU 记录的任务，列出公开运行的主机配置。起步资源表示有案例可查，不能据此认定硬件下限。点击设备下的实现名可查原始记录，数字链接指向其余运行。FreeRL 的计时单独列出，不能用两列的时间直接计算硬件加速比。

- **单项记录**来自训练日志、项目基准或原论文。Isaac Gym 的时间对应论文中各自的训练目标。BipedalWalker 有纯 CPU 记录，型号未披露，另有 [SB3 使用 Tesla T4](https://github.com/danielsolo707/BipedalWalker-PPO/blob/main/README.md) 跑 100 万步约 35 分钟的案例。
- **系列或设备池**只提供范围。[SLM-Lab](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) 的 MuJoCo 系列参考为 L4 / A10G、1–4 小时。[MultiRoom 论文表 6](https://arxiv.org/pdf/2611.07934#page=19)逐任务报告时长，机器包括 i7-12700H 笔记本和两台双 Xeon Gold 5217、双 Quadro RTX 8000 服务器，未指定各任务在哪台机器跑。
- **机器人任务**的五项系列参考来自 [CPO 论文附录 A.6](https://arxiv.org/html/2603.01741v1)。每个条件约 200 亿步，1–4 天是设备池中的总体范围。另有 [ANYmal-C 社区短训练](https://github.com/JkayAy/isaac-lab-rl-workspace)使用 RTX 5060 Laptop，项目只列 64 个环境、1,000 轮，不能将两者相乘当作总步数。
- **未核实**表示缺少对应任务的公开设备依据。Atari 的卡数指主机识别到的数量。[Seaquest 如何在约 40 分钟内完成近千万步](#sea-throughput)另做拆解。

{{candidates}}

[公开硬件、来源与限制](data/public_hardware.csv) · [逐项计时依据](data/resource_evidence.csv) · [两个经典任务的原始用时](data/classic_timing.csv) · [吞吐假设表](data/source/laptop_budget.csv) · [五维难度与九项能力](data/candidates.csv)。情景估计的上下界按预算步数除以假设的最快和最慢吞吐，再除以 60。N4、Walker2d 的估计不能移作 N6、BipedalWalker 的实测时间。

<details markdown="1">
<summary>排期参考 · 每百万步用时、五种子成本及并发假设</summary>

{{costs}}

表按每个种子的实测平均分钟排序。除单列的 CNN84 外均用 P4。难度是五项能力的判断分，不能解释成单位时间收益。以[实际训练步数](data/costs.csv)折算每百万步分钟，便于把任务预算和每步开销分开看。五种子开销按平均分钟 × 5 ÷ 60 估计，反映进程工时。并发时实际等待时间还取决于资源竞争。所有行都含逐次线上评估，硬件与计时边界如下。

**FreeRL 主实验与 SB3 复跑均使用 CPU。** 每个训练进程用 1 个 PyTorch 计算线程。多个独立实验并行时，不同种子会竞争 CPU。FreeRL 的时间跨度从更新前在线评估至末次在线评估，包含期间的日志、保存与中途复评，排除后续最终 30 回合。SB3 复跑计时覆盖 learn 和其中的逐次在线评估，模型保存和冻结复评另计。并发负载不同，跨批次用时只作参考。

[笔记本吞吐情景](data/source/laptop_budget.csv)给出 DistShift 50 万步 3.33–10.42 分钟，Humanoid 500 万步 104.17–416.67 分钟，Seaquest 500 万步 138.89–416.67 分钟。最后一项假设 CPU 加 GPU，本轮则只用 CPU。资料里的 Walker2d、MultiRoom-N4 分别与本表的 BipedalWalker、N6 不同，不替换实测值。[组合预算](data/source/budget_scenarios.csv)按 3 类 × 4 种方法 × 5 个训练种子估算 2.6 亿步，需要 92.1–311.1 进程小时，另计 25% 开销后串行约 4.8–16.2 天。这组数字仅用于排期。

</details>

<a id="speed-samples"></a>

### Seaquest 训练成本与并行方式

{{gpu_costs}}

FreeRL 正式成绩来自 CPU 训练。这里另外用 RTX 5070 Laptop 做了短测，短测副本不进入成绩表。CPU 用时累加两段训练，扣除两段之间的等待。GPU 单进程估计保留最初 24 次的实际时间，接着用第 6–24 次均值估算至第 2,442 次，再用第 2,445–2,454 次均值估算后半程。评估局长随策略变化，约 8–10 小时只适合排期。

**一个模型采样更快，与一批模型更快跑完，是两件事。** 三进程短测共采样 49,152 步，首个进程开始到最后一个完成用时 103.06 秒。表中合计吞吐量覆盖三个模型，无法直接和单个模型的速度相除。短测时 CPU 正式续训也在运行，显存与处理器负载会影响结果。

[逐次计时](data/seaquest_gpu_timing.csv) · [公开运行](data/seaquest_cleanrl_runs.csv) · [采样、更新与计分差异](#sea-throughput)。两种 FreeRL 短测均含逐次在线评估。CleanRL 直接统计训练中的整局得分。

<a id="sec03"></a>

## 03　哪些 PPO 设置可以跨任务沿用

先看公开实现有没有共识，再追问它们在哪些任务上分歧最大。SB3 提供算法，RL Baselines3 Zoo 提供任务配方，CleanRL 用独立脚本展示训练细节。Isaac Gym 和 Isaac Lab 还要分别读仿真任务配置和训练配置。

### 常见参数与例外

{{frequency}}

统计对象为下表的外部配方，排除 FreeRL P4 和本报告独立复跑的 SB3。算法类默认值和具体任务脚本都作为可查条目，同一仓库可能贡献多行。只统计显式写出的值。频数描述这份样本，无法推算社区使用率，也不证明效果。

<details markdown="1">
<summary>查原始配方 · 采样量、优化器、折扣、熵和总训练步数</summary>

{{recipes}}

LR 列为初始学习率。算法类没有指定训练长度时标明由调用方决定。下面补充官方运行入口、任务文件和总交互预算的关系。

其他入口也要区分来源。[Baselines 通用命令](https://github.com/openai/baselines/blob/master/baselines/common/cmd_util.py#L152)给出默认步数，具体运行可覆盖。[RL Starter Files](https://github.com/lcswillems/rl-starter-files/blob/master/scripts/train.py)设定进程数和总帧预算，未传每进程步数时参考 [torch-ac PPO](https://github.com/lcswillems/torch-ac/blob/master/torch_ac/algos/ppo.py#L13)。[RSL-RL](https://github.com/leggedrobotics/rsl_rl) 与 [Tianshou](https://github.com/thu-ml/tianshou) 的算法类本身不能唯一决定训练步数，要读对应任务入口。

</details>

### 哪些 Trick 值得优先实现

相同的 PPO-Clip 目标可以配上不同的训练流程。下面把三套常用代码的具体选择放在一起。CleanRL 此处取 PyTorch 连续控制版，Seaquest 使用的 JAX 脚本另见[第 6 章](#sec06)。

| 实现细节 | [Baselines PPO2](https://github.com/openai/baselines/blob/master/baselines/ppo2/model.py) | [SB3 2.8.0](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/ppo/ppo.py) | [CleanRL 连续控制](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) | 用在 P4 时 |
|---|---|---|---|---|
| 优势标准化 | 小批 | 默认小批 | 默认小批 | 保留，整批计算。分组差异值得单测 |
| 梯度范数上限 | [默认 0.5](https://github.com/openai/baselines/blob/master/baselines/ppo2/ppo2.py) | 0.5 | 0.5 | 分别裁 Actor 和 Critic，每个上限 0.5 |
| 价值函数裁剪 | 开 | 默认关 | 默认开 | 先关。比较时同时检查回报量级和价值误差 |
| 学习率退火 | [连续和 Atari 配方](https://github.com/openai/baselines/blob/master/baselines/ppo2/defaults.py)都开 | 类默认固定 | 默认开 | 固定作对照，退火作为独立变量 |

前两项在所列实现里反复出现，适合成为工程起点。它们在 P4 中始终开启，当前消融无法估计关掉它们会损失多少回报。后两项的默认值有分歧，适合保留为候选。

<details markdown="1">
<summary>查实现 · 网络结构、动作映射、归一化和并行方式</summary>

| 实现 | 网络、归一化与动作 | PPO 更新细节 |
|---|---|---|
| [CleanRL 连续版](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) | 独立 Tanh MLP，正交初始化，状态无关 log_std，原始高斯动作交由环境裁剪，观测和奖励有归一化及裁剪 | 打乱遍历，小批优势标准化，支持价值裁剪和学习率退火 |
| [CleanRL Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py) | CNN、堆帧、像素缩放、离散动作，训练包装包括丢命和奖励处理 | 采集窗口比连续版短，熵系数更高。不能把差异全部归因于 CNN |
| [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) | 默认向量策略使用分开的策略与价值 MLP，归一化由 VecNormalize 等外部包装决定 | 小批标准化，可选 target_kl 提前停止，默认不开价值裁剪 |
| [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml) | 同一算法按环境改并行度与归一化，Walker 开启 normalize | Walker 与 Lunar 的 γ 相同，λ、熵和每批轮数不同 |
| [Tianshou](https://tianshou.org/en/stable/03_api/algorithm/modelfree/ppo.html) / [TorchRL](https://docs.pytorch.org/rl/stable/reference/generated/torchrl.objectives.ClipPPOLoss.html) | 分离策略分布、采样与学习，网络由实验入口提供 | 前者提供双裁剪等选项，后者可独立使用裁剪损失、熵及价值项 |
| [rl_games](https://github.com/Denys88/rl_games/blob/master/rl_games/common/schedulers.py) / [RSL-RL](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py) | 适合并行连续控制，网络和观测处理随任务设定 | 根据 KL 调学习率。P4 实验采用整批更新后的测量时点，只改下一轮 Actor LR |
| [Sample Factory](https://www.samplefactory.dev/02-configuration/cfg-params/) / [RL Starter Files](https://github.com/lcswillems/rl-starter-files/blob/master/scripts/train.py) | 前者可分离采样和学习，后者为 MiniGrid 提供循环策略入口 | 异步时留意策略版本滞后，循环策略要保存序列与段首隐状态 |

</details>

**标准化要写清对象。** 例如小批优势标准化改变当前的策略梯度尺度。观测标准化改变网络输入，奖励标准化还会影响价值目标。比较实现时应记录归一化对象、统计量何时更新，以及评估时有没有冻结。

<details markdown="1">
<summary>查实现 · ElegantRL 931642e 的动作、优化器和采样</summary>

公开源代码采用 [ElegantRL](https://github.com/AI4Finance-Foundation/ElegantRL) 的提交 [931642e3fd46e6a8696020ff77ee8a288e7e53f0](https://github.com/AI4Finance-Foundation/ElegantRL/tree/931642e3fd46e6a8696020ff77ee8a288e7e53f0)，提交日期 2023-02-06。下面讨论 elegantrl 主实现，只按该提交的公开源码解释。

1. [策略网络](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/agents/net.py#L271-L334)使用线性高斯均值、从 0 开始的可学 log_std 和末层 0.1 正交增益。采样存原始动作，环境执行 tanh，确定性评估用 tanh(均值)。离散分支先 softmax 再构造 Categorical，P4 直接传 logits。
2. [优化器与统计量](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/agents/AgentBase.py)使用分开的 AdamW 和 SmoothL1 价值损失。state_value_tau 默认 0 时跳过更新，Walker 示例设 0.01。该提交中 Actor 的标准差更新引用 Critic 的旧标准差，而 Critic 标准差赋给自身。均值会同步，不能把这段实现等同于标准的逐维 Welford。
3. [PPO 更新](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/agents/AgentPPO.py#L125-L178)按时间维长度 T 计算 floor(T×repeat_times/batch_size)，从 (T−1)×N 个位置用 randint 有放回抽样。单条样本实际抽到多少次会变化。代码中优势减全局均值、按时间维求标准差。P4 每轮打乱后无放回地遍历整批。
4. [配置类](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/train/config.py#L30-L55)与[Walker 示例](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L203-L321)有覆盖关系。示例网络 256/128/128，两个 worker。单环境函数写 clip_ratio=0.4，AgentPPO 读取 ratio_clip，当前路径缺省为 0.25。表格采用读取端。示例日志也可能来自其他运行配置，单独列为示例，未按日志反推配方。

</details>

<details markdown="1">
<summary>查实现 · Isaac Gym 和 Isaac Lab 的大规模并行预算</summary>

官方配置把环境数放在任务文件，把采样长度、轮数与 PPO 参数放在训练文件。表中假定单个训练任务按默认值跑到上限，不使用提前终止，也不把 GPU 数再乘一次。

| 任务与仿真器 | 默认环境数 | 每环境采样 | 采样批次上限 | 每批总样本 | 上限交互步 |
|---|---:|---:|---:|---:|---:|
| [ShadowHand](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/ShadowHand.yaml) · Isaac Gym | 16,384 | 8 | 5,000 | 131,072 | 655,360,000 |
| [Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/Humanoid.yaml) · Isaac Gym | 4,096 | 32 | 1,000 | 131,072 | 131,072,000 |
| [Anymal](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/Anymal.yaml) · Isaac Gym | 4,096 | 24 | 1,000 | 98,304 | 98,304,000 |
| [ANYmal-C Rough](https://github.com/isaac-sim/IsaacLab/blob/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L269) · Isaac Lab v2.1.1 | 4,096 | 24 | 1,500 | 98,304 | 147,456,000 |

上表的采样批次上限对应 Isaac Gym 的 max_epochs 或 Isaac Lab 的 max_iterations。mini_epochs 和 num_learning_epochs 分别指定每批内部的优化轮数。ShadowHand 的 8 步和 P4 的 2,048 步是在完全不同的并行规模下使用的。公开代码中的训练目标不能直接用作已发表分数的实测预算。

</details>

<details markdown="1">
<summary>查来源 · 仓库、用途、Stars 和查询日期</summary>

{{library}}

Stars 按日期保留 GitHub 快照，点击数字访问公开接口或仓库。Stars 反映整个仓库关注度，无法推出某项 Trick 的使用比例或因果效果。SB3 与 Zoo 的关系是算法库和配方库。其他仓库含环境平台、世界模型、论文与多策略实现。[按日期保存的仓库统计](data/stars.csv)。

![六项任务难度与公开仓库关注度](figures/landscape.png)

</details>

### DreamerV3 和 TD-MPC2 如何减小任务之间的尺度差异

一个游戏每次得数百分，一个控制任务每步只得几分。若两者原样回归奖励和价值，优化器看到的目标范围会差得很远。这两种算法都把部分调参工作交给随数据变化的变换，并保留任务接口。

| 问题 | DreamerV3 | TD-MPC2 | 对 PPO 的启发 |
|---|---|---|---|
| 输入与表示 | 向量编码可用 symlog 压缩大数值，图像用专门编码器 | 编码后把潜变量分组，用 SimNorm 限制每组的表示尺度 | 先按输入类型选 MLP 或 CNN。混合量纲向量先试 ObsRMS，保留未处理对照 |
| 奖励和价值 | 奖励和价值头在非线性支撑点上做 two-hot 预测 | 在 symlog 空间对奖励和 Q 值进行 two-hot 编码 | 稳定大幅度回归是可检验的方向。改 Critic 时必须把预测还原到与 GAE 一致的单位 |
| 策略更新 | 用回报的第 95 与第 5 百分位差估计尺度，设置下限，缩放优势 | 用 Q 值的百分位差维护滑动尺度，平衡策略目标与熵项 | 先记录尺度、梯度和价值误差。整批优势标准化会抵消同一批上的常数缩放 |
| 任务适配 | 通过世界模型想象轨迹，按动作类型构建分布 | 学习潜空间动力学并规划连续动作，折扣随任务长度变化 | 可借鉴尺度诊断与时域选择。引入规划或想象采样会改变训练数据，应另设算法对照 |

这里的 symlog(x) = sign(x) × ln(1+abs(x))。two-hot 把一个数分配给相邻两个刻度，使模型学习它们的权重。例如目标恰好位于两刻度中间，权重各为 0.5。两者都没有给出能直接移植到所有 PPO 环境的唯一参数表。

一个具体例子来自 TD-MPC2。按其默认代码，长度 H 对应 γ=clip(1−5/H, 0.95, 0.995)，H=200 时是 0.975，H=1,000 时是 0.995。通用的是产生参数的规则。这个折扣仍需在 PPO 上单独检验，尤其当回合上限只是采样限制时。

[DreamerV3 论文](https://arxiv.org/abs/2301.04104) · [编码和预测头](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/configs.yaml#L85-L108) · [回报与优势](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/agent.py#L376-L386) · [TD-MPC2 论文](https://arxiv.org/abs/2310.16828) · [折扣规则](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/tdmpc2.py#L58-L65) · [默认配置](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/config.yaml) · [分布目标](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/math.py) · [尺度更新](https://github.com/nicklashansen/tdmpc2/blob/main/tdmpc2/common/scale.py) · [扩展阅读](docs/PPO_task_guide.md)

<a id="sec04"></a>

## 04　固定一个起点，再提出可检验的假设

**P4** 是这组实验选用的 PPO-Clip 基线。名字来自 BipedalWalker 的动作参数化对照。连续策略直接输出高斯均值，采样后再用 tanh 映射到动作边界。离散策略按类别采样，直接执行动作索引。

| 项目 | P4 实际设置 |
|---|---|
| 网络 | Actor、Critic 各有两个 128 单元 ReLU 隐藏层，dropout 0，无 LayerNorm |
| 优化 | 一个 Adam，两组参数，均从 3e−4 开始，β=(0.9,0.999)，ε=1e−8，默认 LR 固定 |
| 更新 | 单环境 2,048 步，打乱无放回遍历 6 轮，每小批 256，每批完整更新含 48 次 optimizer.step |
| 回报 | γ=0.99，GAE λ=0.95，整批优势标准化，原始状态与奖励默认不做 RMS |
| 损失 | clip=0.2，价值损失为 MSE、系数 1，熵系数 0，Actor 与 Critic 梯度范数分别裁至 0.5 |
| 连续动作 | 线性均值，每维独立可学 log σ 初始 0，限制在 [−10,2]。原始动作计算 log_prob，执行 tanh 后映射至环境边界 |
| 离散动作 | logits 构造 Categorical，采样整数索引直接送入环境。确定性评估取最大 logit 对应索引 |
| 评估 | 第 0 次保留未训练参考值。每次 PPO_learn 后评 1 回合。最终固定复评用 model_final.pth |

<a id="walker-keys"></a>

<details markdown="1">
<summary>查编号 · Walker 的 12 种配置，P4 改了哪两个动作设置</summary>

BipedalWalker-v3 用来检查 PPO 实现能否学会行走，并筛选连续动作的基础设置。A–F 是熵和学习率的两组三档对照。B、P2、P3、P4 是高斯均值是否经过 tanh 与执行动作使用 clip 或 tanh 的四种组合。P4-E 在 P4 上加熵，V2、V3 再改变采样和 GAE。表中编号是这些实验的短名。

{{history}}

A/E/B 与 C/F/D 分别比较固定与分段学习率下不同熵系数。分段组以 B=262,144 步为单位，前 1B 维持 0.0003，1B–1.9B 线性降到 0.00003，9B–12B 再降至 0.000003。V2 和 V3 在每条轨迹上每 256 步额外切一次 GAE，V2 仍在一个环境顺序采集，V3 使用 8 份环境。比较时每次总采样量固定为 2,048。

</details>

### 从现象推到实验

| 假设 | 什么样的任务能检验 | 在相同起点上只改变什么 | 哪个结果会让人放弃这条建议 |
|---|---|---|---|
| H1　混合量纲输入受益于标准化 | Humanoid、LunarLander，对照 Walker | 原始状态 → ObsRMS | 增益只来自一个种子，或多数种子因标准化而退化 |
| H2　控制策略更新幅度可以改善学习 | Humanoid 和 LunarLander | 固定 ObsRMS 后比较原 LR 与 AdaptiveKL，Humanoid 另测固定小 LR | KL 更接近目标但任务回报下降，或固定小 LR 已有同样收益 |
| H3　连续控制的动作范围和探索尺度要一起看 | Walker、Humanoid | 对照均值映射、执行映射、初始 σ、熵和 RewardRMS，每次只改一项 | 动作更少贴边却更多超时，或者改善不能跨种子保持 |
| H4　图像任务需要合适的空间表示 | Seaquest | 固定像素、分辨率、训练预算和奖励，MLP84 → CNN84 | 更换编码器后多数种子没有改善 |
| H5　探索到外奖可以转化为可重复的策略 | MultiRoom-N6 | P4 → Count，再比较计数是否跨回合 | 训练成功增加，冻结评估仍近乎全零 |
| H6　源地图上回报接近的策略可能有不同迁移率 | DistShift | 只用原图选配置，再比较冻结模型在第二张图的成绩 | 源图本身无法通过，或者新布局不再重复差异 |

这些问题按实验机制整理，部分来自已有结果的回顾。下面的证据可以决定下一笔预算投向哪里，不能替代预注册和独立复核。

### 各个 Trick 实际改变哪个量

| 方法 | 相对对照的修改 | 适合检验的假设 |
|---|---|---|
| ObsRMS | 训练时逐观测 Welford 更新，按维减均值除标准差，裁至 ±10，评估冻结 | 大尺度输入是否让同一 LR 的更新过大 |
| RewardRMS | 跟踪折扣累计奖励的方差，以其标准差缩放当前奖励，裁至 ±10，报告仍用外奖 | 回报量级是否压低价值拟合质量 |
| Ortho / ActorHead | 前者隐藏层增益 √2、策略输出 0.01、价值输出 1，偏置 0。后者只动策略末层 | 初始分布与所有层一起改变是否有不同影响 |
| Tanh | 隐藏激活 ReLU 改成 Tanh | 信息是否饱和、动作和价值表达是否受限 |
| LinearLR / AdamEps | 两个网络的 LR 随更新序号线性降，或 Adam ε 从 1e−8 改为 1e−5 | 后期更新幅度和小梯度步长敏感性 |
| Std05 / LogStdM1 | 初始 log σ 从 0 分别换为 log(0.5)、−1，随后均可训练 | 初始探索尺度是否合适 |
| AdaptiveKL | 更新后使用整批 KL 调整下一轮策略 LR，阈值见附录 B | 是否需要随策略变化动态调步长 |
| ObsRMS + AdaptiveKL / Std05 | 对已开 ObsRMS 的模型分别再加自适应或 σ=0.5 | 改变输入尺度后，哪种操作还有额外收益 |
| ObsRMS + LR 4e−5 | 在 ObsRMS 上只固定 Actor LR 为 0.00004，Critic 仍为 0.0003 | 动态调节的收益能否由较小的固定步长解释 |
| Count / CountGlobal | 局部观测与方向计数，内奖 0.05/√N。前者随局清空，后者跨回合累积 | 局部重复访问和长期新颖性的价值 |
| P4 + CNN | 用独立卷积提取图像特征，保留 P4 更新流程 | 帧内空间结构能否提高同预算得分 |
| [VecEnv · 采样实现](docs/REPRODUCE.md#vecenv) | 8 个独立环境进程共享同一策略，每次推理 8 个动作，连续采 256 步 | 每批仍有 2,048 条样本，比较固定复评与实际用时。见[六任务配对结果](#vecenv-results) |

**额外候选。** KL 早停会减少本批实际更新数，和调下一批 LR 的 AdaptiveKL 不同。RND 或 RIDE 面向探索，LSTM 面向历史依赖。奖励极少时先检查正样本是否存在，再比较这些机制，不能用 Critic 误差下降替代任务成功。

<a id="rms"></a>

<details markdown="1">
<summary>按任务检查 · 六个环境如何处理观测与奖励，哪些 RMS 尚未测试</summary>

[采样代码](PPO2.py)中，ObsRMS 对每个输入维度用 Welford 更新均值和方差，再减均值、除标准差并限在 ±10。评估读取冻结统计量。RewardRMS 先算 Gₜ = γGₜ₋₁ + rₜ，用 G 的运行标准差缩放**当前奖励** rₜ，限在 ±10。没有减去奖励均值。回合结束清零累计值，保留跨回合统计。报告始终按原始外奖计分。

| 任务 | 当前输入 | ObsRMS 的取舍 | RewardRMS 的取舍 |
|---|---|---|---|
| LunarLander | 坐标、速度、姿态和着地标记 | 已测，先看各维量纲，保留原输入对照 | 已测，分清稠密奖励和终止奖惩对价值误差的影响 |
| BipedalWalker | 关节、接触、测距等 24 维 | 已测，见[逐种子差值](#obs-walker) | 已测，重点核对[同种子固定复评](#walker-result)，另看摔倒次数 |
| Humanoid | 高维姿态、速度、力等混合量纲 | 优先，五种子都改善，再试小 Actor LR | 已测，不能替代处理输入量纲，也未证明与 ObsRMS 叠加更好 |
| MultiRoom-N6 | 局部视野独热码和朝向，共 984 维 | 可测，低优先。0/1 已同量纲，罕见门或物体通道容易被放大 | 可测，低优先。未到目标时零奖励仍为零，先看开门、覆盖和记忆 |
| DistShift1 → 2 | 同样的独热编码，换图后布局变 | 可测，低优先。若测试只在源图拟合，迁移时冻结，检查罕见位置 | 可测，低优先。外奖稀疏且有界，先检查是否学成只对源图有效的路线 |
| Seaquest | 灰度缩放并除以 255，堆 4 帧 | 已用固定像素缩放，无需默认再做逐像素 RMS | 保留原分。可单测回报缩放，和符号裁剪分开做 |

[网格和图像的输入包装](../benchmark/benchmark_envs.py)决定上述尺度。对出现概率 p=0.001 的二值特征，出现时标准化值约为 (1−p)/√(p(1−p)) ≈ 31.6，裁剪后仍为 10。它可能突出关键线索，也可能放大偶发噪声。极少成功时奖励的运行标准差也容易受第一次成功影响。后三个任务没有这两项 RMS 的直接消融证据，低优先级是设计建议。

</details>

<a id="grade-guide"></a>

<details markdown="1">
<summary>按优先级查表 · S 正确性、A 起步、B 按任务开启、C 专项扩展及来源</summary>

| 级别 | 如何使用 | 保留依据 |
|---|---|---|
| S 正确性 | 必须检查，不能拿错误实现参加消融 | 数据语义、边界处理、概率一致性和评估隔离 |
| A 建议起步 | 优先实现并作为可复现起点 | 成熟 PPO 实现中常见，具体数值允许变化 |
| B 按任务开启 | 保留开关，做配对实验 | 任务机制或训练诊断给出理由后才启用 |
| C 专项扩展 | 单独立项验证 | 可能改变模型、状态表示、训练目标或数据结构 |

本报告按工程优先级分组。分级和建议搜索点是作者判断，来源列说明方法出处或可核对的实现，不能理解为原作者给该方法评级。开源库重复采用也不足以证明普遍提升。S 级中的数值检查按是否实际计算该量执行，例如不计算 KL 的 PPO 无需额外计算它才能满足算法定义。

{{guide}}

[下载分级表](data/trick_guide.csv)。运行均值方差、奖励缩放、价值归一化和优势标准化针对不同对象。即使都称为归一化，也要明确统计对象和更新时机。ObsRMS 在高维混合量纲任务可优先试，在独热状态、已经缩放的像素或 Walker 状态上仍需对照。工程上建议支持这一功能，用哪个任务默认开启由实测决定。

</details>

<details markdown="1">
<summary>核查清单 · 37 项 PPO 实现细节与本实验的对应关系</summary>

[ICLR Blog Track 的 37 项](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)是复现时需要核对的选择。按通用 13、Atari 9、连续动作 9、LSTM 5、MultiDiscrete 1 连续编号。它们针对不同场景，不能把 37 个开关同时打开。[大规模 on-policy 消融研究](https://arxiv.org/abs/2006.05990)提供另一种证据。下表把 FreeRL 已验证的部分与建议分开。

| 编号 | 方法与目的 | P4 及实验中的位置 |
|---|---|---|
| 01–04 | ① 向量采样　② 正交初始化与常数偏置　③ Adam ε　④ LR 退火 | 六项任务都测了 VecEnv，Walker V3 另测串行采样。Ortho、AdamEps、LinearLR 分别改变后三项 |
| 05–08 | ⑤ GAE　⑥ 多轮小批　⑦ 优势标准化　⑧ 裁剪代理目标 | P4 全部使用。按整批标准化，避免把小批重新标准化混进对照 |
| 09–13 | ⑨ 价值裁剪　⑩ 总损失与熵　⑪ 梯度范数裁剪　⑫ 诊断　⑬ 共享或独立网络 | 不裁价值，熵权重 0，两网络独立且分别裁剪梯度。后续批次增加诊断 |
| 14–18 | ⑭ 随机空动作开局　⑮ 跳帧及末两帧取最大　⑯ 丢命边界　⑰ FIRE 启动　⑱ 灰度缩放 | 当前用 ALE 自带帧跳跃与灰度缩放，无额外末两帧池化、随机开局、FIRE 或丢命伪终止 |
| 19–22 | ⑲ 奖励符号裁剪　⑳ 堆帧　21 共享 Nature CNN　22 像素归一化 | 保留原分，堆 4 帧、除 255。P4 + CNN 采用两套窄卷积，和共享 Nature CNN 有区别 |
| 23–27 | 23 对角高斯　24 状态无关 log_std　25 分量独立　26 分离策略与价值　27 动作限制及存储 | 前四项启用，P4 记录原始高斯样本、执行 tanh。历史组比较 clip |
| 28–31 | 28 观测标准化　29 观测裁剪　30 奖励缩放　31 奖励裁剪 | ObsRMS 合并 28、29。RewardRMS 合并 30、31。两组都无法单独分出裁剪的贡献 |
| 32–36 | 32 循环层初始化　33 初始隐状态　34 回合重置　35 按时序切小批　36 恢复段首记忆 | 当前是前馈模型。MultiRoom 若加记忆，需要同步改缓冲、训练序列和复评 |
| 37 | 多离散动作空间按子动作分布求联合概率 | 当前任务只用单个 Discrete 或连续 Box。存在耦合约束时要额外验证动作合法性 |

</details>

<details markdown="1">
<summary>参数字典 · 增大参数意味着什么，第一轮从哪些值开始</summary>

| 超参数 | P4 起点 | 调大时的主要影响 | 第一轮建议控制变量 |
|---|---|---|---|
| γ | 0.99 | 更重视远期回报，也可能增大回报方差 | 对已知延迟使用目标权重反推，比较 0.99 与 0.995 |
| GAE λ | 0.95 | 增加长程残差的权重，减少对短期价值估计的依赖 | 同一 γ 比较 0.9、0.95、0.98 |
| Actor LR | 3e−4 | 策略通常变化更大 | 先看 KL，试 1e−4 或 4e−5 |
| Critic LR | 3e−4 | 价值拟合加快，也可能对移动目标振荡 | 固定策略 LR，比较 EV 和梯度范数 |
| Adam ε | 1e−8 | 小梯度方向的有效步长减小 | 单独比较 1e−5 |
| 策略裁剪 ε | 0.2 | 允许更宽的比值范围，未限制所有状态的 KL | 比较 0.1 和 0.2，并记录超界率 |
| 初始 σ | 1，按维可学 | 连续动作覆盖扩大，更多样本靠近边界 | 对照 0.5、0.75、1，按维看实际动作 |
| 熵系数 | 0 | 鼓励更随机的分布 | 0、0.001、0.01，先按动作类型解释熵 |
| 价值损失系数 | 1 | 改变价值项梯度尺度 | 两网络独立且梯度分别裁剪，不能照搬共享网络的权衡 |
| 环境数 N 和轨迹 T | 1 × 2048 | 固定总批量时，更多环境意味着更短轨迹 | 对比 1 × 2048 和 8 × 256，另控 GAE 切段 |
| 小批和轮数 | 256 与 6 | 增加轮数会多次使用旧策略样本 | 优先分开试小批 128、256 和 3、6、10 轮 |
| 梯度上限 | 0.5 | 减少裁剪的频次 | 分网络先看裁剪前范数分布 |
| 目标 KL | 默认不控制 | 自适应规则通常放宽步长限制 | 以 0.01 为首档，比较 0.005 和 0.02 |
| 计数奖励系数 | 0 | 更偏好未访问观测 | 先比较 0 和 0.05，单列外部成功率 |
| 隐藏层 | 128、128，ReLU | 更宽通常增加容量和计算量 | 输入编码、层宽和激活分开比较 |

这些取值是**起始搜索点**。公共实现的具体取值见[第 3 章](#sec03)，训练后如何调整见[附录 B](#sec10)。不要从表中同时改变整列。

</details>

<a id="sec05"></a>

## 05　实验怎样比较才公平

先设定每个任务能消耗的训练交互步数，再比较同一训练种子的两种配置。单看迭代次数会把每批样本量、每批优化次数和训练量混在一起。例如在 DistShift 上，P4 与 SB3 都采了 245 批、每批 2,048 步，分别执行 48 次和 320 次小批更新。因此同等交互量下可以比较任务表现，无法单独归因给某个 Trick。

| 层次 | 环境 | 每种子的更新次数 × 每次环境步 | 总训练步数 | 作用 |
|---|---|---|---:|---|
| 核心 | Humanoid-v5 | 2,442 × 2,048 | 5,001,216 | 全身控制和后期退化 |
| 核心 | MiniGrid-MultiRoom-N6-v0 | 1,465 × 2,048 | 3,000,320 | 探索到外奖后能否复现 |
| 核心 | ALE/Seaquest-v5 | 2,442 × 2,048 | 5,001,216 | 视觉、资源决策与随机执行 |
| 扩展 | MiniGrid-DistShift1 → 2 | 245 × 2,048 | 501,760 | 原地图成功和迁移成功分别统计 |
| 验证 | BipedalWalker-v3 | 2,000 × 2,048 | 4,096,000 | 验证 PPO 与选择 P4 |
| 验证 | LunarLander-v3 | 500 × 2,048 | 1,024,000 | 离散控制和稳定性 |

<details markdown="1">
<summary>核算预算 · 批量、采样次数与实际梯度步数的换算</summary>

设 N 个并行环境各采 T 步，整批样本量 B=N×T。打乱后无放回遍历 K 轮，若每轮能整除且没有提前停止，梯度步数为 K×B/小批量。这里一次 PPO 更新指采完一批并完成这 K 轮。表中每种子的训练步数排除评估。目标预算不是整批倍数时，具体脚本可能向上或向下取整。

| 配置与任务 | 整批 B | 每批梯度步 | 目标或实际步数 | 批次数 | 全程梯度步估计 |
|---|---:|---:|---:|---:|---:|
| FreeRL P4 · Walker | 2,048 | 48 | 4,096,000 实际 | 2,000 | 96,000 |
| RL Zoo · Walker | 65,536 | 10,240 | 5,000,000 目标 | 77 | 788,480 |
| FreeRL P4 · Lunar | 2,048 | 48 | 1,024,000 实际 | 500 | 24,000 |
| RL Zoo · Lunar | 16,384 | 1,024 | 1,000,000 目标 | 62 | 63,488 |
| CleanRL 连续默认 | 2,048 | 320 | 1,000,000 目标 | 488 | 156,160 |
| CleanRL Atari 默认 | 1,024 | 16 | 10,000,000 目标 | 9,765 | 156,240 |
| FreeRL P4 · DistShift1 | 2,048 | 48 | 501,760 | 245 | 11,760 |
| SB3 默认 · DistShift1 | 2,048 | 320 | 501,760 | 245 | 78,400 |

Zoo 行按[SB3 完整采样循环](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/common/on_policy_algorithm.py)向上取整，Walker 约采 5,046,272 步，Lunar 约采 1,015,808 步。CleanRL 按训练脚本整除算，连续默认实际约 999,424 步。这些都是按代码推算的优化步数，无法替代论文每次运行的真实计数。即便 DistShift 设置了相同交互步数和相同更新次数，默认 SB3 的梯度步数仍约为 P4 的 6.67 倍。网络尺寸、模拟器和吞吐不同，不能由此推出用时倍数。

</details>

### 三种回报各回答什么

| 读数 | 实际算法 | Walker 专题 P4 · seed 3 |
|---|---|---:|
| 最后 | 最后一次更新后，在按序推进的评估环境测 1 回合 | 291.73 |
| 末 50 | 第 1,951–2,000 次更新后得到的 50 个回报求均值，使用 50 个时点的策略 | 286.48 |
| 固定 30 | 加载第 2,000 次最终权重，依次用 seed 91000–91029 重置环境，各测 1 回合再取均值 | 288.25 |

每个散点对应一份独立训练。固定 30 让模型在相同条件下比较，5 个训练种子仍是 5 个模型。**训练和在线评估即使用两个环境实例，也可能抽到相同场景。** 看训练趋势用在线曲线，比较最终策略优先看固定复评，判断泛化还要检查测试场景与训练的重合。

<details markdown="1">
<summary>训练、在线评估与固定复评如何初始化</summary>

| 环境或批次 | 本次在线评估如何开始 | 对读数的影响 |
|---|---|---|
| Humanoid、MultiRoom、主实验 Walker | 训练、评估各建一个实例，先各调用一次 reset(seed=s)，随后各自 reset() | 同回合序号可能出现相同初态、地形或地图。两路回合数推进速度不同，[MultiRoom 已逐次核验](#room-eval) |
| LunarLander、Seaquest 前 500 万步 | 同样从训练种子 s 分别启动 | 环境运行中也可能消耗随机数，不能仅凭起始 seed 推断全程重合 |
| Seaquest 延长段 | 训练、评估分别以 20000+s、30000+s 开局 | 使用分开的随机序列，保留原模型与优化器 |
| DistShift | 分开建环境，源图与目标图各自固定 | 改 seed 不会移动岩浆或起点。换布局需要切换环境 |
| Walker 历史专题及主表 P4 的 seed 3、4 | 当时用深拷贝构造评估环境 | 复制会重建环境并丢失随机数状态。旧曲线只看趋势，五种子比较用固定 30。现有训练入口已统一为独立创建、首次同种子初始化 |

**单环境主实验沿用同种子、独立实例。** [训练入口](train_tricks.py)分别创建两个环境，先各调用一次 `reset(seed=s)`，这次返回的观测不参与训练或评分。之后两边各自调用 `reset()`，随机数生成器互不影响。以 Walker 为例，两边按相同回合序号可以生成相同地形。训练一轮往往走过多个回合，在线评估只走一局，因此同一更新时点两边所处的地形未必相同。

</details>

**滑动平均。** 对每个训练种子 s，第 t 个点的左边界为 max(1,t−49)。先在这个区间算该种子的均值，再沿种子轴取平均和样本标准差。第 1 个点只用第 1 次，第 50 个点用 1–50，第 51 个点用 2–51。第 0 次基线不进入窗口。[Walker 独立专题](../walker/README.md)只画完整的 50 次窗口，从第 50 次起两处采用相同的窗口计算。阴影宽度表示不同训练种子之间的离散程度。

FreeRL 对 91000–91029 分别重置并按地图、起点和朝向去重，DistShift1 和 DistShift2 各有 1 种，MultiRoom-N6 有 30 种。在 DistShift1，末次评估和固定复评都用同一份最终权重并确定性选动作，因此回报相同。固定 30 仍只覆盖一张地图。末 50 次使用不同更新时点的策略，均值可以不同。

<details markdown="1">
<summary>计算细节 · 向后滑动平均、样本标准差与方差</summary>

~~~python
# returns 形状为 [训练种子数, 更新数]，数据从第 1 次更新开始
for t in range(1, returns.shape[1] + 1):
    per_seed = returns[:, max(0, t - 50):t].mean(axis=1)
    line[t-1] = per_seed.mean()
    band[t-1] = per_seed.std(ddof=1)
~~~

阴影为 line ± band，显示种子分散程度，不能当作置信区间或单个地形上的波动。样本方差为 SD²，分母 n−1。若只有一份模型，只显示原值。

</details>

**主比较采用固定 30。** 对同一训练种子取候选减基线，再汇总配对差和胜出数。曲线用来定位学习速度和退化。DistShift 还要在冻结后换地图。

<a id="sec06"></a>

## 06　同一个环境，P4、变体和公开 PPO 差在哪

<a id="comparison"></a>

### 各方案与公开成绩、P4 分别相差多少

两列都用**本行方案的固定 30 回合均分减去参照均分**，正数表示本行较高。差值先计算再四舍五入。**相比公开成绩**时，各库的训练步数、预处理和计分方式可能不同，差值只供参考。**相比 P4**时，限定相同预算、相同训练种子。能逐种子配对时，差值下方列出胜 / 平 / 负，公开实现中仅 DistShift 的 SB3 复跑满足条件。

{{compared}}

**Seaquest 的三行回答两个问题。** n=3 比较相同 5,001,216 步下更换编码器的效果。n=5 单列同一批 CNN 在两个预算的成绩，可查看[逐种子变化](#sea-budget)。单环境 P4 · MLP84 只有 500 万步的 seed 0–2，因此这两行的 P4 和对应差值留空。CleanRL 报告的是训练曲线得分，FreeRL 使用冻结模型复评。

**最优 Trick 组合**取同预算、同训练种子中固定复评均值最高且严格超过 P4 的方案。没有符合条件的方案时标“无”，公开差值改用 P4 并在表内注明。标记“CNN 单列”的行只展示实测值，不参与选优。n=3 用 seed 0–2，n=5 用 seed 0–4。最终推荐还考虑跨种子稳定性。负差和持平的单项结果见[完整消融](#sec09)。

<details markdown="1">
<summary>查看各训练种子的散点和不同库的可比性限制</summary>

- **选优口径**。P4 是不加额外 Trick 的对照。候选包含单项及组合，排除历史 Walker 专题、不同分辨率 MLP42、外部 SB3 和 P4 自身。对候选和 P4 都要求同一批训练种子与相同更新位置。固定最后权重，在 91000–91029 上复评，按各训练种子均值排序。最高候选不超过 P4 时不选入。并列不任意挑选单个赢家。
- **分两层报告**。n=3 用种子 0–2 比较在对应预算有完整复评的候选，n=5 只比较覆盖 0–4 的候选，表内列出各行参与筛选的方法数。五种子结果含原来的前三个，不能当作完全独立的第二次检验。最高分使用了同一套评估数据选优，存在选择偏差。建议另外留出新训练种子与评估种子复核。[统计评估参考](https://arxiv.org/abs/2108.13264)
- **不同预算**。Humanoid-v5 单列 488 次更新的 999,424 步和 2,442 次的 5,001,216 步。前者与 [pdarl 代码对应论文的表 7](https://arxiv.org/pdf/2603.10199#page=32)接近。论文报告每种子的最后 5 次评估均值和跨种子两倍标准误，FreeRL 仅用该时点的一份权重并报样本标准差。不能直接比较误差大小。[公开实现](https://github.com/jgioa/pdarl)
- **相同预算的库对照**。DistShift 直接使用 [SB3 2.8.0 默认 PPO](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) 和统一观测包装，独立训练 5 份 MlpPolicy。只在原图确定最高配置，换图后评估不参与选择。DistShift2 一行沿用 DistShift1 的入选方案，即使其他配置迁移得分更高也不更换。对比的是两套完整方案，含网络、初始化与优化预算差异。
- **无对应检查点时**。不把最后一次训练回报当固定复评，不按比例外推，也不用不同版本的数字替补。SLM-Lab 的 Humanoid 公开成绩来自[1,000 万步配置](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_spec.json)，作为不同预算的背景单列，未核实公开的 500 万步同口径读数。所有分数均保留各自原始奖励单位。

图左只画同预算、同口径的实测点。DistShift 两行增加了蓝色 SB3 复跑点。其他库的公开分数列在右侧，保留其原始误差定义。

![公开 PPO 参照及同预算 P4 与最高配置的种子分布](figures/comparison.png)

[下载三方对比及逐种子成绩](data/comparison.csv) · [完整的三个评价口径](#sec09) · [检查早期和后期的差异](#sec07)

</details>

<a id="atari-switches"></a>

{{contrasts}}

<a id="sea-throughput"></a>

### Seaquest 的 1,000 万步为什么只用了约 40 分钟

[CleanRL 的 JAX 版本](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)用 **8 个游戏环境为同一个策略采样**。每个环境走 128 步，一批共 1,024 个动作决策。目标 10,000,000 步，只跑完整批次，得到 9,765 批 × 1,024 = **9,999,360 步**。余下 640 步不够一批。这个数按单个训练种子累计，单位是智能体决策，与游戏原始画面帧数不同。

| 训练过程 | CleanRL · JAX + EnvPool | FreeRL · P4 + CNN |
|---|---|---|
| 与游戏交互 | EnvPool 并行推进 8 局，8 个观测一起推理。XLA 接口把交互接入 JAX 编译的采样循环 | 单个 ALE 环境，每步经 Python 取动作，逐帧预处理 |
| 网络和优化 | 策略和价值共享卷积。每批 1,024 步，小批 256，4 轮共 16 次小批更新 | 两套独立卷积。每批 2,048 步，小批 256，6 轮共 48 次小批更新 |
| 计分开销 | 从训练中的完整游戏累计原始得分 | 每次更新后另跑一局确定性评估 |

[EnvPool](https://envpool.readthedocs.io/en/latest/) 用 C++ 线程池批量运行环境，提供同步和异步接口。向量化环境指一次接收一批动作并返回一批观测的使用方式，EnvPool 是其中一种实现。以 Seaquest 为例，一次为 8 局各取一个动作，得到 8 条转移，重复 128 次。环境可以并行推进，单局的后一个动作仍依赖前一步的结果。[XLA 接口](https://envpool.readthedocs.io/en/latest/content/xla_interface.html)让 JAX 把环境调用和策略推理放进同一个编译循环，游戏模拟仍可由 CPU 执行。

[FreeRL 的单进程短测](data/seaquest_gpu_timing.csv)中，第 6–24 次每轮平均用时 5.73 秒，其中采样 4.25 秒、GAE 和更新约 0.46 秒、在线评估与保存约 1 秒。优先测试批量采样有实际依据。要分辨 EnvPool 本身的影响，应在相同的环境数量、总采样步数和评估频率下比较两种运行方式。

三条 [W&B 运行记录](data/seaquest_cleanrl_runs.csv)的时长分别是 [40 分 18 秒](https://wandb.ai/openrlbenchmark/envpool-atari/runs/37wpterm/overview)、[40 分 20 秒](https://wandb.ai/openrlbenchmark/envpool-atari/runs/3hx5wpyj/overview)、[40 分 10 秒](https://wandb.ai/openrlbenchmark/envpool-atari/runs/13a17pzl/overview)。平均每种子 **40 分 16 秒**，按总步数除以平均运行秒数，约 **4,139 步/秒**。

**单次训练的负载符合单卡运行。** 主机装有 2 张 RTX 3060 Ti，报告 24 个逻辑处理器。三次运行的 W&B 系统指标分别有 80、80、79 个采样点。GPU 0 有 231 个非零读数，各次平均利用率约 34%。GPU 1 的 239 个读数全部为零。采样只能说明各时点的设备活动，不能证明进程独占或硬件下限。

[运行归档](https://wandb.ai/openrlbenchmark/envpool-atari/runs/37wpterm/files)可核对采样和计分代码。公开成绩表没有逐条列出运行 ID，故这里只用这些同名运行解释耗时。不同实现同时改变了采样、网络、优化和评估方式，不能把速度差全部归给显卡。三个种子各训一个模型，并行启动三个进程也不会让每个模型自动拥有 8 个采样环境。

<details markdown="1">
<summary>Seaquest 网络结构 · 同为 P4 时编码器改动了什么</summary>

**CNN84 使用 P4 的更新与超参数。** 两种 84 像素网络的动作空间均为 18 类。计算量、参数量、初始化消耗的随机数随网络改变，用时不能解释为纯粹的卷积成本。

| 标签 | 输入 | Actor 与 Critic | 两网络可训练参数合计 | 对照用途 |
|---|---|---|---:|---|
| P4 · MLP42 | 4 × 42 × 42 | 7,056 个数直接接两层 MLP | 1,842,067 | 历史分辨率对照 |
| P4 · MLP84 | 4 × 84 × 84 | 28,224 个数直接接两层 MLP | 7,261,075 | 同分辨率正式基线 |
| P4 + CNN | 4 × 84 × 84 | 各自使用 16 通道 8/4、32 通道 4/2、32 通道 3/1 卷积，展平 1,568 个特征再接 MLP | 480,307 | 同一输入改编码器 |

卷积列的两个数为核边长和步幅。以 MLP84 为例，单个网络首层就需要 (28,224+1)×128 个参数。CNN84 通过权重共享和下采样将每帧的空间尺寸从 84 依次缩到 20、9、7，再接相同宽度的全连接层。实际构造网络计数，CNN 两个网络总参数量约为 MLP84 的 6.6%。卷积核会在多个空间位置重复运算，参数更少不保证 CPU 更快。[编码器](components/seaquest_cnn.py) · [策略实现](PPO2.py) · [分组开关](trick_config.py) · [训练入口](experiments/train_followup.py)

</details>

<details markdown="1">
<summary>查原始成绩 · 公开任务版本、预算、参数出处、硬件和时间</summary>

先看参数依据。发布配置与模型卡对应具体成绩。文档脚本、库默认和相邻函数只说明复现起点，可能与生成成绩时的启动参数不同。设备和时间按同一条实验核对。未核实表示查到的材料不足以确认该次运行。

{{protocols}}

[下载逐项配置与成绩来源](data/score_protocols.csv)。其中 `64×4` 表示小批量 64、遍历 4 轮。ElegantRL 按日志的 TrainingTime 从秒换算，GPU 编号不能推出显卡型号。时间、平均回报和误差的统计对象要一起读。

- [pdarl 表 4](https://arxiv.org/pdf/2603.10199#page=29)在 i7-14700K 上并行五次计时。PPO 的 MuJoCo-v4 普通组为 15.54 ± 2.00 分钟，类人组为 32.68 ± 2.79 分钟。表 7 的 Humanoid-v5 分数没有对应的单项时长。
- [SLM-Lab Atari 说明](https://github.com/kengz/SLM-Lab/blob/master/docs/BENCHMARKS.md#phase-4-atari)给出 GPU 运行约 120–180 分钟的系列级估计。Seaquest 该次配置写的是自动选择设备，不能据此确认 GPU 型号或这条曲线的耗时。
- SB3 的三个任务模型卡只按列明的训练字段记载。DistShift 单独用[复跑脚本](experiments/train_sb3_distshift.py)取同一台机器上的时间。CleanRL 和 Baselines 的公开得分无法据步数折算本机分钟数。

[SLM-Lab 同一套基准](https://github.com/kengz/SLM-Lab/blob/master/docs/BENCHMARKS.md)提供了一个跨任务例子。离散 LunarLander 为 8 个环境各 512 步，连续 Humanoid 为 16 个环境各 2,048 步，Seaquest 为 16 个环境各 128 步。三者的每批样本数依次是 4,096、32,768、2,048。若只看更新次数，Humanoid 相同次数就采了 Seaquest 的 16 倍样本。表中 MA 沿用该库的移动平均口径，未把它换算为固定权重回报。

一份模型测很多回合的标准差和多次独立训练的标准差衡量不同问题。表内 ± 沿用来源定义。对照时还要匹配训练步数、环境版本、动作重复、奖励处理、评估是否确定性，以及最后模型或最佳模型。没有同协议成绩的地方保留空缺。[资料包成绩索引](data/source/ppo_benchmarks.csv)和[参数索引](data/source/ppo_hyperparams.csv)含历史记录及待核项，不能直接视为 FreeRL 实验成绩。

</details>

<a id="sec07"></a>

## 07　六个假设，哪些经得起对照

### 与单独使用 P4 相比，哪套配置得分更高

每个格子先计算同一训练种子下两份最终模型的固定 30 回合均值之差，再对配对种子取平均。格内右侧标注胜出数 / 配对数，全部打平时直接标出平局数。颜色表示（胜数 − 负数）/ 配对数，平局计入分母。比较配置时看同一环境、相同种子和预算下的数值。各环境的分数单位不同。

![图 01　各配置相对 P4 的固定复评配对差](figures/effects_vs_p4.png)

**以 DistShift1 为例。** CountGlobal 与 P4 的平均回报同为 0.560714，五个种子逐一打平。LinearLR 为 0.566429，较 P4 多 0.005714。三个成功的模型总共少走了 8 步，另两个种子仍未通关。[换图后的表现](#shift-pairs)另列。这里仅画 FreeRL 的配置，独立复跑的 SB3 见[三方对照](#comparison)。

### 保留已有设置，再改一项有什么影响

下图只列对照组发生变化的四行。其余行的单项对照就是图 01 中的 P4。括号内的设置同时启用，每行用左侧配置减去右侧对照。

![图 02　组合配置与指定对照的固定复评配对差](figures/effects.png)

**为什么 CountGlobal 会多出 0.56071 分？** Count 每个回合重新计数，五个种子最终都未通关。CountGlobal 把访问次数跨回合累积，和 Count 相比有三个种子从失败变成成功。图 02 衡量的是改变计数方式的收益，图 01 显示它刚好回到 P4 的水平。

[下载两种配对差及逐种子数据](data/summary.csv)。`p4_delta` 对应图 01，`delta` 使用每行的 `ref` 作为对照。

灰格没有配对得分。「独热」「稀疏」对应当前优先级，「像素 ÷ 255」「保留原分」说明现有处理。参见[六个环境的 RMS 取舍](#rms)与[掉命和奖励裁剪的区别](#atari-switches)。

### H1　同样做观测标准化，为何结论随环境变化

| 任务 | ObsRMS 相对 P4 的固定复评差 | 提升的种子 | 证据指向 |
|---|---:|---:|---|
| Humanoid-v5 | +3,003.04 | 5/5 | 先开 ObsRMS，再研究学习率 |
| LunarLander-v3 | +28.38 | 4/5 | 值得优先对照，仍有一个种子下降 |
{{walker_obs_row}}

<a id="obs-walker"></a>

{{walker_obs_note}}

Humanoid 的 348 个输入分量混合姿态、速度、惯性与力，LunarLander 有连续状态和二值触地标记，Walker 同时提供关节、接触和测距信息。结果支持把量纲作为**安排消融顺序**的依据。要把差异归因到量纲本身，还需在同一个环境内只改变各通道单位并重复测量。

<a id="human-budget"></a>

### H2　调小更新幅度，收益主要出现在哪一段

**Humanoid 的早期优势取决于对照。** 保持 ObsRMS 开启，Actor 的原学习率为 3×10⁻⁴，固定小学习率为 4×10⁻⁵，AdaptiveKL 从原学习率起步再按 KL 调节。Critic 均为 3×10⁻⁴。第 488 次更新相当于 999,424 步，第 2,442 次为 5,001,216 步。下表只列两个时点都完成五种子固定复评的配置。

{{budgets}}

| 在 ObsRMS 上改用 AdaptiveKL | 第 488 次 · 平均差 / 中位差 / 胜出 | 第 2,442 次 · 平均差 / 中位差 / 胜出 |
|---|---:|---:|
| 相对原学习率 | +454.11 / −518.30 / **2/5** | +3,922.30 / +4,177.39 / **5/5** |
| 相对固定小学习率 | +2,231.83 / +1,195.30 / **5/5** | +162.34 / −57.90 / **2/5** |

**换一组训练种子，在线趋势会反过来。** 以只开 ObsRMS 为例，分别看第 439–488 次和第 2,393–2,442 次更新后的 50 个在线回报。只看 seed 0–2，均值从 4,910.97 降到 3,423.33。加上 seed 3、4 后，五种子均值从 3,473.61 升到 3,923.48。同期五种子的固定 30 回合均值从 3,737.20 变为 3,651.38。前者反映一段训练中 50 份策略的表现，比较两份冻结权重时应看后者。

**约百万步时**，自适应只对这档固定小学习率表现出一致优势。对原学习率，seed 3、4 的大幅改善拉高了均值，另三个种子都下降。**约五百万步时**，固定小学习率和自适应都在五个种子上超过原学习率。两者之间配对差的样本 SD 为 865.81，难以排出稳定先后。固定小学习率参考了前三个种子的自适应轨迹，仍需用新的训练种子验证。

<details markdown="1">
<summary>逐种子看两个对照、ObsRMS 与 AdaptiveKL 的交互，以及单开 LinearLR 的效果</summary>

下表均取自适应组减去同一训练种子的对照组，三种方案都开 ObsRMS。

{{vs}}

**开关 ObsRMS 会怎样改变 AdaptiveKL 的增益？** A = AdaptiveKL − P4，B = 两者同开 − ObsRMS。对同一个训练种子计算 B−A，正值表示开启 ObsRMS 后 AdaptiveKL 带来的增益更大。

{{interaction}}

第 488 次的交互差只有 2/5 为正。到第 2,442 次，交互差 5/5 为正，平均 +3,871.91。单开 AdaptiveKL 相对 P4 的最终平均增益仅 +50.40。证据支持在这个任务的长预算下联合考虑两项设置，不能外推到全部连续控制任务。

**只开 LinearLR**，Actor 和 Critic 同步线性衰减。相对 P4 的最终逐种子差为 +100.19、+3,333.64、+52.85、+433.87、−115.23。平均 +761.06，4/5 为正，中位数 +100.19。seed 1 贡献了净增益的 87.6%，大幅改善主要集中在这个种子。只有 seed 3、4 留有第 488 次复评，不能据此做五种子早期排名。

</details>

**换到 LunarLander**，在已有 ObsRMS 的同三个种子上加入 AdaptiveKL，平均减少 76.02 分，三个都下降。离散 KL 异常修正后这一差异仍存在。要区分调整方向与目标值本身的影响，还需比较相同 KL 规则下不同目标及实际 LR 轨迹。

<a id="walker-result"></a>

### H3　动作幅度、熵和奖励缩放能否一起照搬

**Walker 以最终权重在相同 30 个地形的回报为主要依据。** 主实验和[历史专题](../walker/README.md)中 P4 的 seed 0–2 模型参数一致，90 个固定回报逐项相同。旧专题复制环境时没有保留地形随机状态，在线曲线只用于看趋势。主表 seed 3、4 复用专题记录。

[编号与参数表](#walker-keys)中的五种子配对实验，B、P2、P3、P4 的固定复评均值分别为 281.57、268.51、280.23、288.23。把高斯均值改线性并保留执行 clip 时收益下降。在均值已线性的条件下，改执行映射为 tanh，P4 相对 P2 平均多 19.73 分并赢 5/5。tanh 映射连续且有界，clip 会把两端区间压到相同执行动作。该解释与结果相容，实验未把所有中间机制单独识别。

- P4 加 0.001 熵后，288.23 降到 257.08，5 个种子都下降。换成 B 的参数化后看 E，不能把这一结论外推为所有高斯策略的通则。
- P4、V2、V3 固定每次总采样量和梯度步数。V2 均值 199.45、SD 172.08，其中 seed 1 为 −107.45。V3 回到 284.27。多环境可能降低同批样本相关性，短段也改变 GAE 引导误差。这里只观察到 V3 优于 V2，不能证明方差一定降低。

- **RewardRMS 的结论随种子变化。** 只看前三个种子，固定复评平均多 1.19 分。新增的两个种子均下降，五种子差值为 −10.56 ± 26.47，只有 2/5 提升。保留 Walker 原始奖励。现有样本不足以证明这种缩放在别的任务上有害。

<details markdown="1">
<summary>复核 · 先看三个种子，再看另两个种子</summary>

只考虑已有五种子结果的候选。每行先按 seed 0–2 的固定复评均值选出最高配置，锁定后分别看 seed 3 和 4 的得分减去同种子 P4。两个阶段都用表中所列的交互步数。并列则全部列出。

{{review}}

例如，DistShift1 的 LinearLR 与 Tanh 在前三个种子并列第一。看后两个种子，与 P4 的平均差分别为 +0.0107 和 −0.4661。两种配置在第一次筛选时无法区分。LunarLander 的 ObsRMS 在前三个种子都超过 P4，追加种子却一负一正。

这张表回答的是**换训练种子之后，优于 P4 的方向能否保持**。只有一个候选时没有选优过程。各组已使用相同的 30 个评估种子，这也是对历史结果的回看。两个追加种子无法替代预先留出的独立测试集。[下载按训练种子拆分的差值](data/seed_review.csv)

</details>

### H4　像素输入相同，空间表示还能改变成绩吗

{{sea_note}}

**共同预算只用于 FreeRL 内部比较。** 每个方案的每个训练种子各采样 5,001,216 个环境步。单环境 P4 · MLP84 和 P4 + CNN 每次采 2,048 步。[VecEnv](#vecenv-results) 沿用 MLP84，改为 8 个环境各采 256 步。CleanRL 的公开成绩按训练曲线统计，同名 W&B 运行每种子 9,999,360 步，单独列作参考。

上述三种网络的正式训练和 CNN 延长段均使用 CPU，每个进程设 1 个 PyTorch 计算线程。另做的 [GPU 短测](#speed-samples)只比较用时。

<details markdown="1">
<summary>看编码器对照的全程均值、末 50 和逐种子差异</summary>

以下三组都取到第 **{{common}}** 次更新，末 50 次包含该次。MLP42 与 MLP84 主要比较分辨率，MLP84 与 P4 + CNN 主要比较编码器。

{{sea}}

这里只改变编码器。要回答符号奖励和生命分段是否有效，还需要分别切换这两项。

</details>

<a id="sea-budget"></a>

#### 延长同一批 CNN 的预算

{{extension_status}}

![Seaquest 同一批 CNN 从 500 万步延长到千万步的曲线](figures/seaquest_budget.png)

{{sea_budget}}

虚线表示第 2,442 次更新完成。各模型保留权重、Adam、训练步数及 PyTorch 和全局 NumPy 随机状态。旧断点没有保存 ALE 游戏现场与环境随机状态，训练和在线评估从第 2,443 次更新起各自重新开局。折线表示同一组模型累计训练到千万步，无法逐帧复现一次连续运行的轨迹。MLP 没有同预算终点。[逐种子读数](data/seaquest_budget.csv) · [均值与方差](data/seaquest_budget_stats.csv)

<a id="room-eval"></a>

### H5　出现成功轨迹后，策略学会走六个房间了吗

{{grid}}

**Count 在训练中成功 {{room_train}} 次，在线评估成功 {{room_online}} 次，换一批地图后最终策略成功 {{room_fixed}} 次。** 三列依次衡量训练时采样动作得到的成功、不同更新时点在已见地图上的确定性表现，以及最终策略在另选地图上的表现。三者都只统计到达目标的外部奖励。模型、动作选择和地图同时有变化，不能把三列之间的差距全部归因于换图。

单环境训练和在线评估从相同种子开始。第 0 次基线对应训练第 1 张图，第 1 次更新后的评估对应训练第 2 张图。每次更新采 2,048 步，每局至多 120 步，第一次更新前就走完了至少 17 局，训练始终走在评估前面。

[按配置重建地图序列](data/multiroom_resets.csv)后，每个训练种子的 1,465 个在线场景都与训练对应回合的地图、起点和朝向一致。这里核查的是七种单环境方案共享的 {{room_seeds}} 个种子序列。按每个种子最长的训练记录核对了 {{room_resets}} 次重置，固定种子 91000–91029 对应的 30 张布局没有重合。此处依据[环境重置重建](report/verify_multiroom.py)，没有逐局保存原始地图。VecEnv 的第一个子环境与在线评估从相同种子开始，其余七个使用不同种子。上述重合核验不覆盖这八路训练地图。

**另一项公开对照也能说明探索的难度。** [DMGT 论文表 1](https://arxiv.org/pdf/2611.07934#page=9)使用五个训练种子，SB3 PPO 每个种子训练 200 万步。普通 PPO 的测试回报为 0.000 ± 0.000，先用行为克隆（BC）学习示范再训练为 0.471 ± 0.291，使用 DAgger 收集额外标签的版本为 0.360 ± 0.328。论文表中的 0.604 属于决策模型单独行动。带示范的方案额外使用专家信息，三个 PPO 结果的标准差都按合并测试回合计算。FreeRL 则按每个训练种子的固定复评均值计算标准差，训练步数也不同。这里能提出“是否缺少有效轨迹”的问题，尚不能预测照搬后的增益。

全局计数让重复观测的内奖随访问次数持续衰减，相似房间还可能产生相同局部编码。两者是待验证的原因。下一步先记录最远房间、开门数与内奖衰减，若很少离开第一间房，延长训练未必解决问题。已有[带内在奖励与记忆的公开项目](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results)采用不同表示和预算，不能直接拿其成绩评价本轮实现。

<a id="shift-pairs"></a>

### H6　训练地图成绩相近，换图表现也接近吗

**迁移指同一模型换一张图，不再训练。** 模型只在 DistShift1 学习。DistShift2 把第二条岩浆带从 y=2 移到 y=5，起点和目标不变。用相同最终权重确定性选动作，抵达目标、外部回报大于零就算成功。每个版本只有一个布局，重复 30 个评估种子仍然只有一张图。

![DistShift 原图和迁移图的每个模型](figures/shift_transfer.png)

**P4 和 LinearLR 的原图差距来自路径长度。** 两者均在 seed 1、3、4 成功。P4 的通关步数依次为 19、19、17，LinearLR 为 17、15、15。LinearLR 在这三个回合共少走 8 步，所以五种子均值只从 0.5607 提高到 0.5664。若按末 50 次在线评估，P4 的 0.7287 反而高于 LinearLR 的 0.5664 和 SB3 的 0.5631。后期平均表现和最终权重的排名可以不同。

**原图上都成功 3/5，换图后表现不同。** P4 原图成功的三份模型换图后全部落入岩浆。LinearLR 的 seed 3、4 和 SB3 的 seed 1、3 都能通过新图。两者的迁移成功率同为全体 2/5、原图成功子集 2/3，只有 seed 3 共同成功。LinearLR 唯一增加的设置是 Actor 和 Critic 同步线性降学习率。第 k 批的学习率为 3×10⁻⁴ × (1−(k−1)/245)。

**DistShift2 只用于测试。** 两张图的成绩在训练结束后分别记录。训练和选择配置时没有查看或使用 DistShift2 的成绩，比较时沿用 DistShift1 选出的方案。这个结果能说明策略在这一处布局变化下的表现，推广到更多地图还需要测试其他布局。

<details markdown="1">
<summary>查看所有方案的迁移分母、路径步数和失败原因</summary>

{{transfer}}

原图和迁移成功以固定复评回报大于 0 判定。学会后迁移的分母仅含最终权重在原图成功的模型，分母为 0 时留空。曾在线成功指训练过程中至少一次更新后确定性评估成功。曾成功后失效只计曾在线成功且最终原图失败的模型，分母为该组所有训练种子。

{{shift_finding}}

{{replay}}

例如 P4 seed 0 的末 50 次均值为 0.8964，最后单次和冻结原图得分都为零。这样的模型先在原图失效，不能算作迁移失败的证据。这次只比较了一对固定布局，结论限于这两张图。[逐模型迁移、首次成功与退化](data/shift_pairs.csv) · [FreeRL 复现实验](experiments/train_distshift.py) · [SB3 对照实验](experiments/train_sb3_distshift.py)

</details>

<a id="vecenv-results"></a>

### 采样实现对照　八个环境能省多少时间，回报会变吗

**六项任务的平均用时都缩短了，固定复评没有一致提升。** 每轮都收集 2,048 步，P4 单环境连续采样，VecEnv 让 8 个环境进程各采 256 步，集中做批量推理。两者均用 CPU，打乱遍历 6 轮，每轮 8 个小批。轨迹长度、GAE 分段和采样并行度一起变化，不能把成绩变化单独归因于其中一项。

{{vecenv}}

箭头从 P4 指向 VecEnv。用时比采用两组平均分钟数之比，包含在线评估，训练时的并发负载也会影响读数。差值为同种子 VecEnv 减 P4，SD 为配对差的样本标准差。Walker 的历史种子 3、4 只用于固定复评。MultiRoom 配对 {{room_paired}}，Seaquest 配对 0–2，其他任务的固定复评配对 0–4。

![P4 与 VecEnv 按共同种子比较在线回报、用时和固定复评](figures/vecenv_paired.png)

- **对时间敏感时**，可以优先短测向量化采样。Humanoid 的平均训练用时从 74.9 降到 28.3 分钟，固定复评从 648.3 降到 623.3。这里只比较原始 P4，尚未验证与 ObsRMS 组合的成绩。
- **对最终成绩敏感时**，保留单环境对照。Walker 前三个种子平均提高 5.66 分，加入种子 3、4 后平均下降 8.58 分，主要受种子 4 下降 59.89 分影响。DistShift1 从 3/5 个训练种子成功降至 1/5。{{room_vec}}。
- **Seaquest 的编码器仍是 MLP84**。三个共同种子平均提高 38.2 分，配对差的标准差为 272.3。VecEnv 五个种子均值为 550.8，不能直接用它减去三个 P4 种子的均值估计增益。

<details markdown="1">
<summary>查看 VecEnv 全部五个种子的曲线及独立汇总</summary>

![六个环境共 30 组 VecEnv 训练与可用 P4 记录](figures/vecenv_all.png)

[逐种子配对数据](data/vecenv_pairs.csv) · [所有种子的三种读数](data/summary.csv) · [采样与 GAE 实现](docs/REPRODUCE.md#vecenv)

</details>

<a id="sec08"></a>

## 08　拿到一个新任务，先改哪个设置

结论按证据强度区分。强推荐限定到相同环境和近似预算。只有一个任务的证据时，不把规则推广到同一大类的所有环境。

### 从任务特征选择第一项对照

从最接近的一行开始，每次只换一项。**实验支持**限于表中任务和训练预算。**公开实现支持**表示可找到对应的公开配方，不能据此确认单项增益。**理论假设**需要做对照，**尚未验证**表示现有实验没有覆盖。

| 任务特征与代表环境 | 优先做什么 | 暂不优先 | 证据与适用范围 |
|---|---|---|---|
| 高维、量纲混合 · Humanoid | 先开 ObsRMS，再对照固定小 Actor LR 和 AdaptiveKL | 只开 AdaptiveKL | **实验支持** · [约五百万步](#human-budget)两种组合都赢原 LR 5/5。两种组合之间没有稳定赢家 |
| 低维连续控制 · Walker | 线性均值、tanh 执行、初始 σ=1、熵系数 0 | 默认打开两种 RMS，或直接把 σ 减半 | **实验支持** · [动作对照](#walker-result)和五种子复评支持保留 P4。其他连续任务要复测 |
| 离散控制、输入量纲混合 · LunarLander | 先对照 ObsRMS | 默认衰减学习率或叠加 AdaptiveKL | **实验支持，仍需复核** · 5 个种子中 4 个提高，追加两种子平均只提高 4.19 |
| 稀疏长程探索 · MultiRoom-N6 | 分开记录首次成功、开门数和未见地图成功率，再测记忆与示范 | 只改优化器，或用内奖判断成功 | **公开实现支持** · [示范训练](#room-eval)有公开案例。**尚未验证** · FreeRL 的 Count 最终成功 {{room_fixed}} 次 |
| 像素动作决策 · Seaquest | 先固定灰度缩放与帧堆叠，测试 CNN。追求吞吐量时参考[MLP 并行对照](#vecenv-results) | 逐像素 ObsRMS，或同时更改奖励与生命分段 | **实验支持** · 与同预算 MLP84 配对的 3 个种子换用 CNN 后都提高。**公开实现支持** · [EnvPool](#sea-throughput) 有吞吐案例，独立收益待测 |
| 布局迁移 · DistShift | 冻结源图选择，只在新布局测试。LinearLR 作为对照 | 按目标图分数选优 | **实验支持，范围有限** · [两张固定图](#shift-pairs)有结果，更多独立布局尚未验证 |
| 仅终点连续分数 | 先确定是否优化无折扣总分，再比较完整轨迹与 λ | 直接裁掉终点分的幅度 | **理论假设，尚未验证** · [终点评分设计](docs/PPO_task_guide.md#terminal-score)给出可复核的回报分解，未进行金融实验 |

优势标准化、梯度裁剪等[常用工程设置](#sec03)保留在统一基线中。没有逐项关闭的对照，无法估计它们各自的增益。

<details markdown="1">
<summary>按任务查起点 · 连续、离散、像素、稀疏、迁移和终点评分</summary>

| 任务特征 | 起点 | 首次额外对照 | 保留条件 |
|---|---|---|---|
| 常规向量 | P4 的 γ=0.99、λ=0.95、LR=3e−4、clip=0.2 | 改动前固定原始对照和预算 | 排除动作索引、GAE 与评估错误 |
| 低维离散控制 | 分类策略，熵 0 | ObsRMS，再单测熵 0.01 | 固定复评提高且多数种子同方向 |
| 低维连续控制 | 线性均值、执行 tanh、σ=1、熵 0 | σ 或动作映射分开试 | 最差种子、超时和通关都要看 |
| 高维连续机器人 | 先验证输入尺度，保留原始对照 | ObsRMS 后对照 Actor LR 4e−5 与目标 KL 0.01 | 小预算和长预算分列 |
| 图像决策 | 堆 4 帧，84×84 归一化像素，离散 CNN | 同分辨率对比 MLP | 相同步数、原始游戏分数与分钟 |
| 长程稀疏探索 | 离散 P4，独立记录外奖 | 计数系数 0.05，必要时简化到 N4 | 训练探索必须转化为确定性成功 |
| 地图迁移 | 源图调参，冻结后才测试目标图 | 随机性和记忆分开测 | 报全部模型与源图成功模型两个分母 |
| 仅终点连续评分 | 若优化无折扣终点分，γ 从 1 起试，λ 比较 0.95 和 1 | 先保留完整回合，验证目标回推 | 只作候选，未在金融任务验证 |

面对延迟奖励，可先用目标回推。若希望 H 步后的奖励保留权重 w，则 γ=w^(1/H)。例如 H=100、w=0.5 时约为 0.9931。GAE 中远端 TD 残差的权重是 (γλ)^k。γ=0.99、λ=0.95 时 50 步后约为 0.047。这说明末端信号传播会衰减，价值函数估计也会影响传播。改变 γ 会改变优化目标，不能单凭回报曲线自动选取。

</details>

### 下一轮实验按什么顺序做

优先用很小的改动区分相互竞争的解释。先验证现有假设，再扩大到未覆盖的能力。下面是待做项。

| 优先级 | 尚不确定的问题 | 最小新增实验或复评 | 验收指标 |
|---|---|---|---|
{{sea_next}}
| 高 | Seaquest 的采样开销来自哪里 | 保留 P4 + CNN 的每批 2,048 步，先比较 1×2,048 与 8×256，再固定 8×256 换成 EnvPool，保持计分方式一致 | 分别记录采样、更新、在线评估时间，另核对环境包装和固定 30 回报 |
| 高 | Seaquest 差距来自奖励还是生命分段 | 同起点和步数分别测两个开关的关关、开关、关开、开开，其他参数不动 | 原始整局得分、存活、固定复评与丢命前后 TD 残差 |
| 高 | 小固定学习率能否兼顾 Humanoid 早期速度 | 预先固定一个新 LR，或前高后低两段式，对照自适应，优先留出 seed 5–7 | 第 488、2,442 次固定复评，首次达标和退化次数 |
| 高 | N6 卡在找门还是记忆 | 先加房间覆盖和开门次数日志，再只改计数表示或只加循环网络 | 首次成功步、成功率、最远房间、未见地图 |
| 高 | DistShift 的迁移结果能否在其他布局上重复 | 另留训练种子与未用于方案选择的新布局，复核源图成功后的迁移率 | 全体与源图成功子集的迁移率 |
| 中 | Walker 的 σ 通关差异是否来自起步不足 | 固定其他参数，只加 σ=0.75。另行复核 V2 异常种子 | 超时、前进距离、贴边率、最差回报 |
| 中 | Lunar 的自适应失效是目标还是 LR | 在 ObsRMS 下单测固定小 LR，再改一个 KL 目标 | LR 轨迹、动作熵、后期固定复评 |
| 补覆盖 | 持续任务上的时间截断 | 先用 Pendulum 的基线，固定训练种子和步数，比较跨截止点的价值误差及两个 γ。需要持续运动时加 HalfCheetah | 不同时间上限下的固定复评与截断点 TD 残差 |
| 暂缓 | 高成本精细操作、动力学泛化、终点金融任务 | 独立定义测试协议后再开展 | 不纳入当前六任务结论 |

<a id="sec09"></a>

## 附录 A　逐任务曲线、三种读数与方差

与 P4 的配对差只取共同种子，绝对成绩用该配置的全部种子。主表按训练目录去重，专题和主实验出现相同模型时不增加样本量。所有图的颜色和阴影解释见[评估口径](#sec05)。

{{quick}}

**先看三个读数会怎样改变判断。** Walker 专题 P4 的 seed 2 最后一次只得 87.83，末 50 次为 292.72。主实验同种子的最后一次为 302.29。两条曲线测试的地形不同，固定 30 回合后两者都为 289.10。对照第 7 章的 DistShift seed 0，它的末 50 次还较高，最后一次和冻结复评却都失败，交付最终模型时应优先检查固定复评。

<details markdown="1">
<summary>查看所有任务的固定复评散点和同种子连线</summary>

![全任务固定复评散点](figures/overview.png)

![同一训练种子配对连线](figures/pairs.png)

</details>

**表格读法。** 最后、末 50、固定 30 都按独立训练种子报告均值 ± 样本 SD。AUC/N 是从第 1 次至末次的原始在线回报算术均值，即按更新步长求矩形面积再除以更新数。分钟为每种子平均训练时间。差值用固定复评逐种子相减，正差才算赢。不同 n 的行不要直接相减。图中同一 P4 在多个面板重复显示，只统计一次。点击每张表后的展开项查看三种读数、每个种子和方差。

**首次达标怎么算？** 对每个训练种子，从第 50 次更新起检查最近 50 个在线回报的均值。**半数达标**表示至少一半种子曾经达标时的更新序号，分母包含从未达标的种子。**达标者中位数**只在达标的种子内计算。首次越线不保证持续达标，也不要求多个种子同时高于达标线。[逐种子首次达标记录](data/thresholds.csv)

- Humanoid 的 ObsRMS 首次达标为 352、427、511、675、未达。第 511 次才有 3/5 达标，4 个达标种子的中位数为 469。
- Walker 的 Std05 只有 1/3 达标。533 是唯一达标种子的首次越线时间，整组始终未达到半数。

{{allresults}}

<a id="sec10"></a>

## 附录 B　诊断指标与计算细节

判断修改前，先确认数据流。旧策略的 log_prob 必须来自采样时同一动作。固定整批，尚未梯度更新时 ρ 应接近 1，KL 应接近 0。若偏离，先查动作映射、旧权重、归一化状态和维度。当前训练记录以整批更新后指标为主，不能倒推出更新前每项都通过检查。

### 怎么计算，观察到什么再调

| 指标 | 分母与公式 | 出现异常时先查 | 优先做的单变量实验 |
|---|---|---|---|
| 精确 KL | 同批旧状态，D_KL(旧‖新)，连续动作先对维求和再对状态平均 | 单次更新过大、维度数、非有限值 | 先减 Actor LR 或减少轮数，分开实验 |
| ApproxKL | d=新旧所选动作 log_prob 之差，取 mean[exp(d)−1−d] | 是动作样本估计，和全分布 KL 持续偏离时检查极端概率比 | 记录比值分位数并复核动作存储 |
| Clip Fraction | 所选动作概率比超出 [0.8,1.2] 的样本比例 | 和 KL 同时升高时检查更新幅度。超界比例不等于损失被实际截断的比例 | 固定 clip，先改 LR |
| 熵与每维 σ | 离散熵上限 log K。高斯熵为各维 0.5 log(2πeσ²) 之和 | 离散是否过早确定，连续探索是否不足 | 只改初始 σ 或熵系数，勿同时改 |
| 动作均值与贴边 | 标准化动作绝对值 >0.95 的分量数 / 全部动作分量数 | 对照确定性均值和随机动作分布，定位单一维度 | 固定初始 σ 后测动作映射 |
| 解释方差 EV | 1−Var(回报目标−旧价值)/Var(回报目标) | 目标方差近零时跳过，负值说明残差方差更大 | 查看回报尺度与 Critic LR |
| 梯度范数 | 分开测 Actor 和 Critic，每个小批裁剪前的 L2 范数再平均 | 连续大梯度、价值损失主导、输入爆值 | 比较观测或奖励缩放，保留原分数 |
| Actor LR | 当次实际学习率，更新结束后才调下一轮 | 过早到下限或反复振荡 | 用实际 LR 的典型值做固定对照 |
| 回合长度、结束原因 | 完成、超时和失败各自计数 | 得分低究竟是摔倒还是没有走完 | 把步数与前进距离、动作幅度联合分组 |
| 首次成功与成功率 | 成功次数 / 真实回合数，训练、在线与复评分开 | 探索不到或随机会做、确定性不会做 | 检查内外奖励比例和访问覆盖 |
| 种子分散和泛化差 | 同种子实验差值、样本 SD、最差种子、测试域减训练域 | 均值被少数成功模型主导 | 补新种子和冻结后的未见环境评估 |

<details markdown="1">
<summary>策略比值、GAE 与连续动作的对数密度</summary>

记 z 为缓冲区中的原始动作，π₀ 为更新前策略。PPO 的策略目标是在旧策略采样的状态与动作上，最大化下式的平均值。

~~~text
ρ = exp(log πθ(z|s) − log π₀(z|s))
J = mean[min(ρ A, clip(ρ, 1−ε, 1+ε) A)] + c_ent × mean[H(πθ)]
δₜ = rₜ + γ (1−terminatedₜ) V(s′ₜ) − V(sₜ)
Aₜ = δₜ + γλ (1−doneₜ) Aₜ₊₁
~~~

其中 done 是终止或截断。时间截断把 reset 前的 γV(s′) 预加到学习奖励，随后关掉该步 bootstrap mask，防止重复计值。两种结束都切断 GAE。单纯采满 2,048 步时保留末状态估值，段尾优势递推置零。对照 [PPO 论文](https://arxiv.org/abs/1707.06347)和 [GAE 论文](https://arxiv.org/abs/1506.02438)。

连续动作的 log_prob 张量为 [B,D]，先沿 D 求和得到每条样本的联合对数密度，再构造比值。用同一 tanh 映射时比值中的雅可比相消。熵项按原始高斯各维求和，再沿 B 平均，记录的是变换前的熵。离散动作每条只有一个所选动作的对数概率，解析 KL 则覆盖所有动作。

</details>

<details markdown="1">
<summary>Humanoid · 更新幅度、价值误差和梯度</summary>

![Humanoid 的更新幅度与优化诊断](figures/diagnostics.png)

{{diag}}

数据仅取 Humanoid 的种子 3、4。先算每种子阶段中位数，再对两个种子求均值。贴边率在对应区间按比例取均值，σ 是各维阶段中位数的平均。EV 使用更新前的价值估计。横向比较时注意 17 维联合 KL 和 4 维联合 KL 的尺度不同。[所有可用诊断和逐维 σ](data/diagnostics.csv)包含前 488、末 50 和全程三段，短任务以现有长度为限。

在这两个种子上，ObsRMS 末 50 次的联合 KL 约 0.584，而叠加 AdaptiveKL 后约 0.014。两组价值解释方差均较高，表现仍有差距，说明只看 EV 容易遗漏策略更新幅度。AdaptiveKL 以 0.01 为目标，若 KL>0.02，下一轮策略 LR 除以 1.5。若 0<KL<0.005 则乘以 1.5。范围 [1e−5,1e−3]，Critic 不跟随。这是 FreeRL 实验规则，跨任务还需核验阈值。

</details>

<details markdown="1">
<summary>跨环境 · KL 和学习率的训练轨迹</summary>

以 LunarLander 为例。三个 ObsRMS + AdaptiveKL 模型的末 50 次 Actor 学习率中位数分别约为 0.000667、0.000444、0.000444，都高于 P4 的 0.0003。三者 KL 中位数都贴近 0.01，固定复评却全部低于同种子的 ObsRMS。Humanoid 上同一规则反而把步长压低。满足目标 KL 只能说明策略变化幅度接近目标，不能保证更新方向对任务有利。单独的 LunarLander ObsRMS 在 seed 0–2 缺少这一组诊断，所以还不能用配对 KL 证明回报下降的原因。

下表覆盖全部有更新诊断的配置。各列对每个种子截至该次更新的最近 50 次按上一节的方法汇总，再对种子等权平均。截止位置有多个值时按种子顺序排列。Seaquest 在这里统计 500 万步主实验，千万步结果见[延长训练](#sea-budget)。缺列显示为破折号，完整的每个种子和三个区间见 [diagnostics.csv](data/diagnostics.csv)。

{{coverage}}

[记录位置](PPO2.py#L402-L447)中 KL、熵、σ 和裁剪比例在整批优化结束后计算，采样贴边率用这一批更新前采到的动作。下表的最终模型贴边率则沿冻结策略确定性轨迹计算，分母和评估时刻不同。

</details>

<details markdown="1">
<summary>连续动作 · 贴边率、通关与超时</summary>

{{bound}}

只取共同种子 0–2，按每个最终模型的 30 回合确定性轨迹先汇总，再对模型等权平均。随机预期列将同一批状态下的高斯分布积分到 ±atanh(0.95) 之外，未切换到随机策略重走轨迹。Walker 四组另核对了合计 360 个回合的终止原因。Humanoid 高分模型贴边较少，但 Walker 初始 σ 约 0.368 的组反而 90 回合全超时。贴边率是诊断量，不能直接作为越低越好的优化目标。[每份模型](data/boundary_models.csv) · [Walker 逐回合](data/walker_outcomes.csv)

</details>

<details markdown="1">
<summary>数值稳定性 · 离散策略 KL 下溢的定位与修正</summary>

PPO-Clip 的代理损失不需要解析 KL。本实验的 diagnostics 或 AdaptiveKL 在整轮优化后额外读取 KL。分类分布中，某个未选动作的概率极小时，float32 可能把它舍入为零，即使归一化 log π 有限。旧计算会把旧概率大于 0、新概率等于 0 的项视为无穷大。[修复处](PPO2.py#L402-L420)利用已有对数概率，保留非有限值检查。

~~~python
kl = (old_dist.probs * (old_dist.logits - dist.logits)).sum(dim=-1)
mean_kl = kl.mean().item()
~~~

![九个原中断位置之前的 KL 与修正后重放](figures/interrupted_kl.png)

原中断轮在写日志之前就触发了非有限检查，原始曲线只画到前一次更新。橙色点来自保留原配置与种子的重放。不能把它误当成原日志已保存的 KL，也不能把同一个种子的失败前缀和重放当作两次独立训练。[逐更新数据](data/interrupted_kl.csv) · [LunarLander 的 166 个复核批次](data/lunar_kl.csv) · [原始报错与训练目录](logs/followup_20261213-001228/interrupted_kl/README.md)

LunarLander 6 个重放均在原位置重复异常，166 个批次、288 个状态，双精度整批误差上界约 2.35e−8。[详细快照与复核](logs/lunar_kl_20261213_1627/diagnosis.md)。以下是 Seaquest 三次原始中断与对应重放的核查结果。

{{kl}}

[Seaquest 新旧 KL 核对](logs/sea_humanoid_20261213_1652/progress.md) · [原始验证程序](components/seaquest_kl.py) · [断点续训验证](logs/sea_humanoid_20261213_1652/resume_check.md)。原始最佳模型缺少整个游戏现场。另行实验保存本局起点、随机数状态、帧和本局输入后，恢复时重放动作，完成下一次 2,048 步更新与评估逐项一致。本次[千万步续训入口](experiments/train_seaquest_10m.py)已单独接入游戏现场恢复。

</details>

### 数据与复现

[实验配置](data/hyperparameters.csv) · [逐模型原始数据](data/runs.json) · [统计结果](data/summary.csv) · [评估种子明细](data/fixed_returns.csv) · [Star 快照](data/stars.csv) · [公共成绩](data/benchmarks.csv) · [开源参数](data/recipes.csv) · [复现方法与实验记录](docs/REPRODUCE.md) · [扩展技术笔记](docs/PPO_task_guide.md)
