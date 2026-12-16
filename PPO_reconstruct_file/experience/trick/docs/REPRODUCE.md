# PPO 消融实验的复现与数据来源

[返回研究报告](../README.md) · [交互实验台](../index.html#explore)

## 从哪里开始

以下路径和命令均从 `PPO_reconstruct_file/experience/trick` 出发。只看成绩可直接打开 [index.html](../index.html)。重建页面和启动训练是两个独立操作。

| 目的 | 文件 | 使用方式 |
| --- | --- | --- |
| 调整 PPO | [PPO2.py](../PPO2.py) · [主配置](../../../config.py) | 本目录的独立实验实现读取主配置，训练前复制参数 |
| 选择要测的设置 | [trick_config.py](../trick_config.py) | `VARIANTS` 和 `PPO_OVERRIDES` 指定各方案相对 P4 的改动 |
| 选择环境、预算和种子 | [experiment_config.py](../experiments/experiment_config.py) | `ITERATIONS` 为基础四任务，`followup_jobs()` 列出复验组合，`VEC_BUDGETS` 为六任务向量化采样 |
| 跑基础消融 | [train_tricks.py](../train_tricks.py) | `--env` 选任务，`--workers` 设并发训练数 |
| 复验已有任务 | [五环境复验](../experiments/train_followup.py) · [Walker 补种子](../experiments/train_walker_reward.py) | 五环境入口先生成计划，指定 `--run` 后才启动该计划 |
| 比较迁移能力 | [DistShift](../experiments/train_distshift.py) · [SB3](../experiments/train_sb3_distshift.py) | 训练图与测试图分开，两种实现都支持 `--smoke` |
| 采样、续训与测试 | [并行环境](../components/vec_env.py) · [向量化训练](../experiments/vecenv/train_vecenv.py) · [CNN 续训](../experiments/train_seaquest_10m.py) | 见下方各专题，启动前可用 `--help` 查看选项 |

`analysis/` 处理指定批次，`report/` 汇总研究报告，`data/` 和 `figures/` 保存报告的表格与图。普通训练写入新批次，追加种子和断点恢复沿用指定批次。整份报告只收录指定的正式批次，路径见 [collect.py](../report/collect.py)。更换批次前需对齐预算、种子、网络和评估方式。

`train_tricks.py` 从主配置读取 `use_speed`。传 `--baseline` 或 `--no-use-speed` 仅关闭 CPU 加速，传 `--use-speed` 开启。两种方式都保留所选的 Trick 和原采样环境数。比如 `ObsRMS_AdaptiveKL` 关闭加速后仍会更新观测统计量，并依据 KL 调节下一次 Actor 学习率。

实验版保留独立的 [PPO 更新和采样](../PPO2.py)，与普通 PPO 共用 [PPOAcceleration](../../speed/adaptive_ppo.py)。环境数以 `tricks.num_envs` 为准，未指定时为 1。CNN 仍经过完整卷积编码器。Seaquest 从历史配置恢复时，无 `use_speed` 字段按关闭处理。比较结果时请固定种子、环境数、总步数和评估方式。

## 新旧批次与日志目录

新批次按 `logs/实验名称/时间戳/` 保存，时间戳采用 `YYYYMMDD-HHMMSS-ffffff`。基础消融在 `Ablation/` 内按环境拆为 `batch_0`、`batch_1` 等子批次。重画四环境曲线时，`--campaign` 既可填原十位编号，也可填新时间戳。`--tanh-vs` 用相同的编号规则。对比表与曲线写入 `logs/comparisons/`。

新短测保存在 `logs/smoke_tests/实验名称/时间戳/`。历史正式目录保持原位，批次清单见[本地日志索引](../logs/README.md)。日志、模型和索引不随 Git 分发。在没有原始日志的机器上，可以直接使用已导出的数据重建报告。

## 训练目录和评估口径

共 306 / 306 份主表训练记录，按目录去重。主表按训练目录去重，Walker P4 的 seed 3、4 在两个视图中复用，工时只计一次。

[配置源文件](../../../config.py)中有历史用途的 eval_interval 和 eval_episodes 字段。本次按 num_iterations 训练，实际间隔由 iteration_eval.interval=1 控制。[导出表](../data/hyperparameters.csv)的 eval_interval 表示实际每几次更新评估一次，episode_eval_interval 单独保留按回合训练时读取的值 5。SB3 复跑在每次更新后评估，不使用该历史字段。通用 normalize_obs 和实验分支 tricks.obs_rms 是两个独立开关。

### MultiRoom N6 补齐训练种子

[单环境补跑入口](../experiments/train_multiroom_extra.py)使用 P4、Ortho、LinearLR、Count、Tanh、AdaptiveKL、CountGlobal 的 seed 3、4。每个种子运行 1,465 次更新，固定复评使用 91000–91029。原三种子未启用共享加速，补跑保持关闭。VecEnv 沿用已有五种子。七个并发进程各训练一个独立模型。

从 experience/trick 目录运行 `python experiments/train_multiroom_extra.py --workers 7`。批次目录位于 `logs/MultiRoomN6/`，报告读取 [collect.py](../report/collect.py) 中的 `GRID_EXTRA`。14 组都完成后再合并，重建地图序列，核对在线评估及固定复评与训练地图的重合情况。报告已有五种子时，训练入口会阻止重复补跑。

<a id="vecenv"></a>

### VecEnv · 从单环境换到向量化采样

同一个训练种子只有一套 Actor 和 Critic。P4 在一个环境连续采 2,048 步，VecEnv 用 8 个进程各采 256 步。每轮仍重排 6 次，每小批 256 条，共 48 步梯度更新。进程并行节省的时间、批量推理的收益和轨迹长度的影响会同时出现。Walker V3 是逐条执行 8 条轨迹，不能直接用作跨进程加速的证据。

训练种子 s 首轮取 0、1、2，再用 3、4 补齐。第 i 个环境首次设种 s + 10,000 × i，随后各回合继续自己的随机序列。按 P4 的初始化顺序，第一次 reset 仅设种，第二次 reset 取初始观测。在线评估独立创建一个环境并用 s 初始化。固定复评只加载最终权重，使用 91000–91029。DistShift1 冻结后另测 DistShift2。不同种子不保证不同的地图。

每批按时间与环境保留形状 [256, 8]，逐列计算 GAE。正常段末使用各自的下一状态估值，保留环境现场。真正终止时关闭自举。仅时间截断时从 final_obs 取重置前的状态，补一次 γV，再切断递推。批量优势在全部 2,048 条样本上标准化。

| 环境 | 更新次数 | 每种子环境步数 |
|---|---:|---:|
| DistShift1 | 245 | 501,760 |
| LunarLander-v3 | 500 | 1,024,000 |
| MultiRoom-N6 | 1,465 | 3,000,320 |
| BipedalWalker-v3 | 2,000 | 4,096,000 |
| Humanoid-v5 | 2,442 | 5,001,216 |
| Seaquest-v5 · P4 MLP，4×84×84 | 2,442 | 5,001,216 |

本组沿用 CPU 和每个训练进程 1 个 PyTorch 线程。Seaquest 比较相同分辨率的 MLP，不将 CNN 或千万步续训成绩并入。并发负载会影响用时。报告取第 0 次在线评估到最后一次在线评估的墙钟时间，不含进程创建与最终复评。

从 experience/trick 目录执行以下命令。workers 是并发训练任务数，每个任务另有 8 个环境进程。短测单独建目录，不进入正式比较。

~~~powershell
& ../benchmark/.venv/Scripts/python.exe -B experiments/vecenv/train_vecenv.py --smoke --workers 3
& ../benchmark/.venv/Scripts/python.exe -B experiments/vecenv/train_vecenv.py --workers 5
~~~

新正式批次保存在 `logs/VecEnv/<时间戳>/`，旧批次保持原路径。全部完成后自动生成 VecEnv_vs_P4.csv 和 VecEnv_vs_P4.png。也可把正式批次目录传给 [analysis/report_vecenv.py](../analysis/report_vecenv.py) 刷新已完成的配对。CSV 包括末次、末 50、最终固定 30、时间及逐种子差值，差值取 VecEnv 减去 P4。学习曲线先对每种子取最近至多 50 次的均值，再画跨种子均值与 ±1 样本标准差。该脚本汇总最初的三个种子。包含追加种子的表和图由 `report/build_report.py` 生成。

如需在训练过程中自动更新对照图，可另开一个终端执行 `python analysis/report_vecenv.py <批次目录> --watch`。脚本监测 batch.log，每 30 秒检查一次完成数，批次结束后退出。

[配置](../trick_config.py) · [训练入口](../experiments/vecenv/train_vecenv.py) · [并行环境](../components/vec_env.py) · [PPO 与 GAE](../PPO2.py) · [边界测试](../tests/test_vecenv.py)

首轮完成 18 组，追加种子 3、4 的 12 组也已完成。[扩展入口](../experiments/vecenv/extend_vecenv.py)只在原批次成功且早于指定截止时间时追加。原始结果在[该批次](../logs/vecenv_1214235649_20261214-235649-415406/added_seeds_3_4/combined/)，汇总见[六任务配对表](../data/vecenv_pairs.csv)。MultiRoom 的 P4 与 VecEnv 配对种子为 0–4。Seaquest 的 P4 只有种子 0–2，额外两个 VecEnv 种子只进入绝对成绩。Walker 的 P4 在固定复评用五个种子，配对曲线与用时只用前三个。

### Walker 的历史记录与种子

主表保留原 seed 0–2，加入专题 seed 3、4。每个模型都训练 2,000 次更新，固定评估使用最终权重和同一组 91000–91029。重叠的 0–2 已核对最终模型参数，且 90 个固定回报逐项相等。**五种子固定复评可以直接比较，不用重训 P4。** 同一个种子在两张表出现不能增加样本量。

[历史专题](../../walker/README.md)当时用深拷贝生成在线评估环境。[主实验](../train_tricks.py)另建评估环境，训练和评估首次重置都传入训练种子。Gymnasium 1.1.1 的 Walker 使用 `EzPickle`，深拷贝时只传递 `render_mode` 和 `hardcore` 两个构造参数。此前通过 `reset(seed=s)` 初始化的随机数状态不会传递。[当前专题代码](../../walker/PPO2_walker.py)与主实验均独立创建两个实例，首次分别用同一个训练种子初始化，随后各自使用 `reset(seed=None)` 推进。主表 P4 的最后、末 50 和曲线保留各自原记录。要对比完全一致的线上初始化方式，在实验台选「配对种子 0–2」。五种子结论主要看固定 30。

| seed | 主表 P4 来源 | 主表最后 | 专题最后 | 主表末 50 | P4 固定 30 | RewardRMS 固定 30 | 同种子差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 主实验 | 289.91 | 287.01 | 274.91 | 275.92 | 296.52 | +20.60 |
| 1 | 主实验 | 294.12 | 292.40 | 284.50 | 293.33 | 261.74 | -31.59 |
| 2 | 主实验 | 302.29 | 87.83 | 296.93 | 289.10 | 303.67 | +14.56 |
| 3 | 专题复用 | 291.73 | 291.73 | 286.48 | 288.25 | 251.80 | -36.45 |
| 4 | 专题复用 | 297.81 | 297.81 | 291.30 | 294.57 | 274.62 | -19.95 |

五种子固定 30 上，RewardRMS 为 **277.67 ± 22.15**，P4 为 **288.23 ± 7.39**，配对差为 **-10.56 ± 26.47**，2/5 提升。新增 seed 3、4 的平均差为 -28.20。

### Humanoid 的中途权重

先固定五个训练种子和 30 个评估种子。第 488 次是 999,424 步，第 2,442 次是 5,001,216 步。早期 P4 与 ObsRMS 的 seed 0–2 通过原设置短重放补测，前 488 个在线回报与原记录逐点核对。短重放不增加独立训练次数。第 488 次共可查到 42 份模型的 1,260 条回报，含这 6 份重放。第 6 章只纳入覆盖该行全部种子的候选，第 7 章同时比较两个时点的五个完整配置。LinearLR 的中途读数仅含 seed 3、4。逐回合数据中的 fixed_488 单独标识中途复评。

### DistShift 的独立复跑

DistShift 记录 50 / 50，含已有的 3 个 P4 和独立 SB3 复跑。

各方案只用 DistShift1 训练和选择配置。DistShift2 仅用于冻结模型的迁移测试。使用相同的 984 维独热网格与方向、7 个离散动作和原始奖励，每种子 245 次更新、501,760 次环境交互。P4 的种子 0–2 来自已有记录，核对配置、模型和两张图的评估种子后复用。补训 P4 的种子 3、4，原消融测 7 组 Trick，随后增加 VecEnv。SB3 使用独立的公开算法包，统一评估但保留默认优化与网络。训练种子 0–4 都取最后权重，分别在两张图上用 91000–91029 评估。

### Seaquest 的原始记录和续训

Seaquest 的单环境训练、VecEnv 训练及 CNN 续训均为 `use_gpu=False`、`cpu_threads=1`。[训练脚本](../experiments/train_seaquest_10m.py)从第 2,442 次的最终权重、Adam、训练计数、PyTorch 与全局 NumPy 随机状态继续，保留 5,001,216 步历史，目标为 10,000,384 步。旧权重没有保存正在玩的 ALE 游戏，故第 2,443 次起新开一局，训练、线上评估初始种子分别为 20000+s、30000+s。累计用时排除两批之间的停机时间。第 2,442 次更新已用旧批末状态估值并清空缓冲区，新局不会接入上一批的 GAE。新断点从第 2,443 次起保存两路环境的本局起始模拟器状态、环境随机状态、帧栈和已执行动作。恢复时重放本局动作并核对末帧栈。[恢复测试](../tests/test_seaquest_resume.py)核对 seed 0 在第 2,443 次存档后恢复再更新一次的结果。

原批次使用训练种子 0、1、2。[补跑种子 3、4](../logs/Seaquest10M/20261215-151649-813004/batch.log) 时，用两个独立 CPU 进程分别训练单环境 P4 + CNN。每个种子在 5,001,216 步保存最终模型并用固定种子 91000–91029 复评。5 个 CNN 种子均已延长到 10,000,384 步，并用同样的 30 个种子再次复评。VecEnv 使用 MLP84，未参与这次补训。

```powershell
& ../benchmark/.venv/Scripts/python.exe -B -X utf8 -u experiments/train_seaquest_10m.py --extra-seeds
```

每次运行都会创建新批次。`logs/Seaquest10M/<时间戳>/5M/` 保存第一阶段，父目录保存续训记录。进入续训后可用 `--resume <批次目录>` 恢复。报告读取 [collect.py](../report/collect.py) 的 `SEA_CNN_ADDED` 指定批次。两个种子的续训都通过校验后，运行 `report/build_report.py --refresh` 可纳入五种子统计。与单环境 P4 · MLP84 比较时，仍只有种子 0、1、2 成对。

附录 A 和实验台保留 500 万步的配对对照，避免把同一模型的两个时点重复计作独立训练。[每种子进度和三项读数](../data/seaquest_budget.csv) · [跨种子统计](../data/seaquest_budget_stats.csv) · [续训序列及固定回报](../data/extensions.json)。[CleanRL 同名运行](../data/seaquest_cleanrl_runs.csv)每种子实采 9,999,360 步。[官方表](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)的 1,240.30 ± 419.36 是训练曲线统计，未逐项确认与这三条运行 ID 的对应关系。训练包装与确定性复评的差异见[吞吐对照](../README.md#sea-throughput)。

### 奖励裁剪与按生命切段的数值例子

| 事件 | 当前 P4 与 P4 + CNN | CleanRL JAX + EnvPool 对应脚本 |
|---|---|---|
| 决策这一步共得到 +100 分 | 学习奖励 +100 | `reward_clip=True`，学习奖励 +1 |
| 损失一条命但游戏继续 | 继续估计下一状态价值，优势可跨过掉命时刻传播 | `episodic_life=True`，训练在掉命处结束一段，下一条命接着玩 |
| 一整局累计得分 | 原始游戏分数 | 另从 `info["reward"]` 累加原始得分，游戏结束或超时才结算 |

**奖励裁剪改变奖励大小。** [EnvPool 0.6.4 的实现](https://github.com/sail-sg/envpool/blob/v0.6.4/envpool/atari/atari_env.h#L170-L224)先合计动作重复期间的得分，再取符号。三个决策步分别奖励 +20、+100、+500 时，学习信号变为 +1、+1、+1，零仍为零，负分变为 −1。这样压低罕见高分的影响，也舍弃了不同奖励的大小关系。RewardRMS 使用随训练变化的除数，在未触发限幅时仍保留相对大小。

**按生命切段改变信用分配。** [EnvPool 处理剩余生命](https://github.com/sail-sg/envpool/blob/v0.6.4/envpool/atari/atari_env.h#L138-L166)，[CleanRL 的 GAE](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L309-L328)读取训练用 done。假设掉命时还有命，r=0，V(s)=8，V(s′)=10，γ=0.99。P4 两个 mask 都为 1，TD 残差是 0+0.99×10−8=1.9。若按生命切段，相当于这一步两个 mask 都为 0，残差为 0−8=−8，后续优势不再传回。差值来自去掉下一状态价值，没有额外写入死亡罚分。这也与时间截断时补回末状态估值的逻辑不同。

[训练回报记录](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L186-L222)可跨生命累计原始分数。因此训练奖励、GAE 分段和公开成绩要分别读。该脚本虽然声明了 `clip_vloss`，实际[价值损失](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L346-L357)直接使用半均方误差。此次延长训练保留原始奖励和整局边界，只增加预算。

### 训练硬件与用时

[Seaquest 成本表](../README.md#speed-samples)单列 CPU 主实验、CUDA 单进程与同卡三进程短测。附带的 [GPU 原始时间](../data/seaquest_gpu_timing.csv)中，single_start 为从头训练 24 次，single_late 为读取第 2,442 次权重后训练 12 次，parallel 为三个进程各训练 8 次。三进程计时使用所有记录中最晚的 wall_end 减去最早的 wall_start。每个进程使用独立权重，与向量环境中的共享策略不同。

FreeRL 实验机器为 Intel Core Ultra 9 275HX，24 个逻辑处理器，系统可见内存约 63.36 GiB，NVIDIA GeForce RTX 5070 Laptop GPU，驱动报告显存 8,151 MiB，驱动 595.97。Windows 构建 26200，当前复核环境 Python 3.11.5、PyTorch 2.9.1+cu130、Gymnasium 1.1.1、MuJoCo 3.3.7、MiniGrid 3.0.0、ale-py 0.11.2。

**本报告汇总的训练均使用 CPU。** 每个训练进程用 1 个 PyTorch 计算线程。DistShift 增量实验最多同时训练 8 个 FreeRL 模型和 3 个 SB3 模型。五环境复验最多并行 9 个任务，此前补实验最多 10 个，本次 2 个 Walker 和 3 个 Seaquest 进程，独立任务并行与单策略 8 环境采样分开计数。FreeRL 的时间跨度从更新前在线评估至末次在线评估，包含期间的日志、保存与中途复评，排除后续最终 30 回合。SB3 复跑计时覆盖 learn 和其中的逐次在线评估，模型保存和冻结复评另计。并发负载不同，跨批次用时只作参考。

## 代表性任务的环境细节

### LunarLander-v3　怎样算一次好着陆

- 8 维状态依次是位置、线速度、角度、角速度和两条腿的触地标记。位置声明范围 ±2.5，线速度和角速度 ±10，角度 ±2π，触地为 0 或 1。动作 0–3 对应关机、左侧发动机、主发动机和右侧发动机。
- 令 Φ=−100‖位置‖−100‖速度‖−100×绝对倾角+10×触地腿数。普通步奖励为 Φ 的相邻差，减去 0.30×主发动机功率和 0.03×侧发动机功率。撞毁或水平越界该步为 −100，稳定静止为 +100。外层上限 1,000 步。
- 地面与初始扰动随随机序列变化。先看着陆质量和各动作概率，再比较状态标准化。[环境说明](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

### BipedalWalker-v3　少摔倒也可能低分

- 24 维观测包括机身角度和速度、关节角和角速度、触地信息、10 条测距射线。角度通道约束在 ±π，速度通道声明为 ±5，触地为 0/1。4 个关节控制量各在 [−1,1]。
- 令 Φ=130x/30−5×机身绝对倾角。普通步回报为 Φ 的增量减去 0.00035×80×各动作绝对值之和。摔倒或退到起点左侧时该步覆盖为 −100，到达终点即结束。上限 1,600 步。
- 地形与初始力不同。记录通关、超时、失败和前进距离，避免把低速度误判为稳定。[环境说明](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)

### Humanoid-v5　活着与向前走

- 348 维向量覆盖姿态、速度、惯性、作用力和接触信息，观测空间声明无穷边界。17 个动作均在 [−0.4,0.4]。网络输出先通过 tanh，再缩放到力矩范围。
- 默认回报由 1.25×质心前向速度、健康时的 5 分、−0.1×动作平方和及接触成本组成。接触成本按外力平方和乘 5×10⁻⁷ 并限制上界 10。躯干高度离开健康区间 (1,2) 会终止，外层上限 1,000 步。
- 初始位置和速度有扰动。先检查输入尺度、联合 KL 与每维 σ。v4 与 v5 的观测和接触代价有变化，分开比较。[环境说明](https://gymnasium.farama.org/environments/mujoco/humanoid/)

### MultiRoom-N6　到第六间房的路径

局部 7×7 网格按物体、颜色和状态做独热展开，再拼接 4 维方向，得到 984 维二值向量。文字任务未输入网络。7 个动作包括转向、前进、拾取、放下、操作与结束指令。要连续移动、定位门、打开门，最后到达目标。成功得 1−0.9t/120，其他步外部奖励为 0，最多 120 步。房间拓扑、门和位置随 seed 变化。先看有多少训练轨迹抵达过目标。[环境说明](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/)

[重建并核对地图](../report/verify_multiroom.py)时，从 trick 目录使用 benchmark 的 Python 环境运行 `python report/verify_multiroom.py`，需保留原训练目录和相同版本的 MiniGrid。该环境在 reset 时生成布局，动作执行不消耗布局随机数。按训练时的首次设种、后续无参 reset 顺序复现，比较地图编码、起点和朝向。单环境的每个训练种子取七组中最长的已完成回合数加一，包含最后一次 reset。固定 30 的重合检查只比较物体类别网格，忽略颜色、开关状态、起点与朝向，见[核验结果](../data/multiroom_resets.csv)。

### DistShift1 → DistShift2　学会路线还是学会避险

输入同为 984 维，动作数 7。抵达目标得 1−0.9t/252，碰到岩浆结束且得 0，最多 252 步。不同版本改变危险区域布局。先检查源地图是否学会，再看同一模型到目标地图的表现。初始策略就失败的种子不能用来单独证明泛化失败。[环境说明](https://minigrid.farama.org/environments/minigrid/DistShiftEnv/)

### Seaquest-v5　同时看运动、氧气与目标

原生灰度帧缩放为 84×84 并除以 255，最近 4 帧共 28,224 个数，动作是 18 个摇杆和按键组合。使用游戏原始得分增量，击敌、救援潜水员、上浮结算等产生奖励，要在有限氧气下安排目标。沿用游戏终局，未把每次丢命设为新回合。帧跳跃 4，重复上一动作概率 0.25，模拟器每局上限 108,000 帧。一次训练更新的 2,048 步指对外决策步，不能直接与原始帧数混用。[ALE 说明](https://ale.farama.org/environments/seaquest/)

## 重建报告与复核数据

- [实验配置](../data/hyperparameters.csv) · [逐模型原始数据](../data/runs.json) · [统计结果](../data/summary.csv) · [评估种子明细](../data/fixed_returns.csv) · [Star 快照](../data/stars.csv) · [公共成绩](../data/benchmarks.csv) · [开源参数](../data/recipes.csv)
- [早期实验入口与文件说明](EXPERIMENTS.md) · [补实验计划](../logs/sea_humanoid_20261213_1652/plan.json) · [资料来源清单](../data/source/sources.csv)。资料包中的时间、难度和推荐配置保留各自口径。本报告仅将保留完整训练日志的运行计作本报告的实测。
- 在 trick 目录用项目解释器执行以下命令。默认使用随报告保存的快照，不重新训练。追加 --refresh 会重新抽取本批日志，需要 benchmark、walker 和 trick 三个训练目录中的对应日志。HTML 内嵌图片、表格和曲线，外部参考、原始日志和独立下载文件需要网络或仓库目录。

~~~powershell
& ../benchmark/.venv/Scripts/python.exe -B report/build_report.py
& ../benchmark/.venv/Scripts/python.exe -B report/build_report.py --refresh
& ../benchmark/.venv/Scripts/python.exe -B report/check_report.py
~~~

前两条生成命令按需选一条。第三条[独立复算](../report/check_report.py)三个读数、方差与配对差，再核对固定评估的每个回合、页面导航和内嵌图。生成入口为 [report/build_report.py](../report/build_report.py)，正文模板在 [report/chapters.md](../report/chapters.md)。原始日志在各自的 logs 目录，重建快照不启动训练。

**本轮补实验。** [Walker 补种子](../experiments/train_walker_reward.py)分别运行默认的 RewardRMS 与 `--algo ObsRMS`，各补 seed 3、4。见 [RewardRMS 日志](../logs/walker_reward_extra_20261214-151120-409462/batch.log)、[ObsRMS 日志](../logs/walker_obs_extra_20261214-173159-870266/batch.log)和 [CNN 日志](../logs/seaquest_10m_20261214/batch.log)。[报告跟踪脚本](../report/watch_report.py)等同一配置的两份 Walker 固定复评齐备后重建主表。ObsRMS 单独使用 `report/watch_report.py --walker-obs` 跟踪，见 [ObsRMS 刷新记录](../logs/walker_obs_extra_20261214-173159-870266/report_refresh.log)。CNN 每增加约百万共同环境步，或新增一份完整复评时更新[第 7 章的续训表](../README.md#sea-budget)和实验台。每次均运行独立校验，[刷新日志](../logs/seaquest_10m_20261214/report_refresh.log)记录完成或报错。总工时只统计主表，CNN 新增用时见[延长训练明细](../data/seaquest_budget.csv)。

- 只刷新当前补跑进度可用 `report/build_report.py --progress`。Walker 的新模型需要 `--refresh` 才能入主表。自动刷新运行时不要同时重建同一份输出。
- 若机器中断，先确认原训练进程已停止。新批次用同一解释器执行 `experiments/train_seaquest_10m.py --resume logs/Seaquest10M/<时间戳>`，不带路径的 `--resume` 只指向旧批次 `logs/seaquest_10m_20261214`。已核验的种子自动跳过，其余从新目录内最近有效断点恢复。常规每 10 次更新保存一次，另存第 2,443 与 4,883 次。仅加载本实验自行生成的可信权重。`report/watch_report.py` 只跟踪报告选定的历史批次。

DistShift 重放只加载自己生成的可信模型。若更换了 DistShift 训练记录，在刷新快照后再运行以下两条命令，更新终止原因和正文。直接阅读报告无需模型文件。

~~~powershell
& ../benchmark/.venv/Scripts/python.exe -B report/verify_shift.py
& ../benchmark/.venv/Scripts/python.exe -B report/build_report.py --text-only
~~~

### 验证训练入口和交互页面

从 trick 根目录执行以下命令。KL 和并行采样测试使用短序列。Seaquest 恢复测试需要已有的 CNN 断点，只在临时目录运行。网页测试需要 Node.js、可加载的 Playwright 及 Chromium，可用环境变量 `CHROME_PATH` 指定 Chrome，截图写入 `logs/previews/qa/`。

~~~powershell
& ../benchmark/.venv/Scripts/python.exe -B train_tricks.py --help
& ../benchmark/.venv/Scripts/python.exe -B experiments/vecenv/train_vecenv.py --help
& ../benchmark/.venv/Scripts/python.exe -B tests/test_seaquest_resume.py
node tests/test_report.cjs
Push-Location ../..
try {
    & ./experience/benchmark/.venv/Scripts/python.exe -B -m unittest experience.trick.tests.test_policy_kl experience.trick.tests.test_vecenv experience.trick.tests.test_log_paths
} finally {
    Pop-Location
}
~~~
