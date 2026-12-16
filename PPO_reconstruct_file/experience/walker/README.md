# BipedalWalker-v3 的 PPO 消融实验

12 种配置，每种用训练种子 0、1、2、3、4 从头训练。每个模型完成 2,000 次 PPO 更新，共 4,096,000 个训练环境步。在相同 30 个地形上复评，P4 的五种子平均回报为 **288.23 ± 7.39**，P4 加 0.001 熵奖励为 **257.08 ± 12.44**。图中的误差均按训练种子计算。

**比较最终策略时，以[固定 30 个地形的复评](#fixed-30)为主。** 学习曲线用于观察训练趋势。以 P4 的 seed 2 为例，第 2,000 次更新后的单回合回报在本专题为 87.83，在[主实验](../trick/README.md#sec09)为 302.29。换成相同的 30 个地形后，两次训练的平均回报都是 **289.10**。

**为什么同一个训练种子的曲线会不同？** 旧版专题用 `deepcopy` 创建评估环境。Gymnasium 1.1.1 的 Walker 在复制时只用构造参数重建环境，先前通过 `reset(seed=s)` 设置的随机数状态没有随之复制。因此两次在线评估可能遇到不同地形。现在专题与主实验都分别创建训练和评估环境，首次各调用一次 `reset(seed=s)`，之后各自用 `reset()` 推进。下图和表格保留原始训练记录，未重新训练。

两批 P4 中分别训练的 seed 0、1、2，最终 Actor 和 Critic 参数逐项一致，90 个固定地形回报也逐项相同。主实验的 seed 3、4 直接复用本专题记录。两张表合计仍按五个训练种子统计。

![12 组的参数、5 个训练种子在 30 个地形上的复评及跨种子误差](Walker_ablation_overview.png)

## 第 2,000 次更新后，模型得了多少分？

同一次训练结束时可以查看三种读数，其中第一、三项使用第 2,000 次更新后的同一套权重，第二项汇总最后 50 次更新各自的策略表现。以 **P4、训练种子 3** 为例：

| 读数 | 计算方式 | 回报 |
|---|---|---:|
| 第 2,000 次更新当场评估 | 第 2,000 次 `PPO_learn` 完成后，在评估环境执行 1 回合。取 TensorBoard 的 `Eval/Average Return` 在 step 2000 的原值 | 291.73 |
| 单种子学习曲线的末点 | 这条训练记录第 1,951～2,000 次更新后各测得 1 个回报，取这 50 个数的均值 | 286.48 |
| 总览图中的 seed 3 点 | 加载第 2,000 次更新后保存的 `model_final.pth`，在固定的 30 个评估种子上各测 1 回合，取均值 | 288.25 |

训练中每次评估调用 `reset()`，地形沿评估环境的随机数序列变化。固定地形复评显式传入 **`range(91000, 91030)`，即 91000、91001、…、91029（含首尾）**。每个最终模型都用完全相同的 30 个种子。一个评估种子决定这个 Walker 回合的地形和初始随机扰动。训练种子 0～4 则分别对应五次独立训练。两种评估都使用确定性动作，取 Actor 的均值后应用该组的动作变换。

下表给出所有组的**第 2,000 次更新当场单回合原值**。最后两列分别是五个当场回报的均值 ± 样本标准差，以及每个种子的平均训练分钟数。

| 组别 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 当场回报（均值 ± SD） | 分钟/种子 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 285.32 | -101.59 | 279.80 | 283.04 | 282.29 | 205.77 ± 171.83 | 35.81 |
| E | 303.31 | 47.57 | 306.96 | 302.00 | -93.10 | 173.35 ± 185.81 | 37.55 |
| B | 305.81 | 300.06 | 304.90 | 312.32 | 306.05 | 305.83 ± 4.37 | 39.03 |
| C | 281.55 | 283.89 | 279.21 | 289.00 | 8.74 | 228.48 ± 122.89 | 40.59 |
| F | 296.14 | 293.83 | -75.72 | 9.25 | 290.56 | 162.81 ± 181.48 | 38.21 |
| D | 296.23 | -93.84 | 285.50 | 283.13 | 296.67 | 213.54 ± 171.94 | 40.97 |
| P2 | 279.02 | 289.96 | 295.43 | 289.17 | 282.21 | 287.16 ± 6.54 | 39.84 |
| P3 | 305.09 | 297.42 | 305.21 | 312.78 | 297.37 | 303.57 ± 6.44 | 43.38 |
| P4 | 287.01 | 292.40 | 87.83 | 291.73 | 297.81 | 251.36 ± 91.49 | 38.31 |
| P4_entropy_0001 | 285.26 | 279.31 | 281.86 | 279.96 | 282.33 | 281.74 ± 2.33 | 38.50 |
| V2 | 300.35 | -133.33 | 41.81 | 276.47 | 281.80 | 153.42 ± 192.29 | 38.38 |
| V3 | 301.78 | 297.02 | 293.49 | 297.49 | 293.82 | 296.72 ± 3.36 | 37.78 |

**第 1,951～2,000 次更新的滑动均值（学习曲线末点）。** 每个 seed 列先对该次训练最后 50 次更新后的单回合回报取平均。最后一列对五个种子的这五个均值取平均及样本标准差（`ddof=1`），对应学习曲线在 x=2,000 的实线与误差带。例如 P4、seed 2 的末次单回合为 87.83，最近 50 次均值为 292.72。

| 组别 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 末点回报（五种子均值 ± SD） |
|---|---:|---:|---:|---:|---:|---:|
| A | 284.53 | 84.12 | 258.03 | 271.79 | 266.90 | 233.07 ± 83.82 |
| E | 304.17 | 286.48 | 306.53 | 262.97 | 255.66 | 283.16 ± 23.25 |
| B | 301.87 | 258.66 | 285.23 | 294.74 | 301.92 | 288.48 ± 18.02 |
| C | 274.85 | 201.84 | 88.51 | 286.89 | 264.28 | 223.27 ± 82.17 |
| F | 294.20 | 287.93 | 149.30 | 234.00 | 287.68 | 250.62 ± 61.66 |
| D | 261.98 | 204.43 | 185.70 | 192.76 | 296.43 | 228.26 ± 48.54 |
| P2 | 270.18 | 287.83 | 258.06 | 272.51 | 264.91 | 270.70 ± 11.07 |
| P3 | 288.73 | 298.14 | 224.08 | 311.74 | 296.42 | 283.82 ± 34.41 |
| P4 | 270.47 | 279.77 | 292.72 | 286.48 | 291.30 | 284.15 ± 9.17 |
| P4_entropy_0001 | 255.18 | 244.27 | 265.27 | 280.64 | 270.87 | 263.25 ± 14.06 |
| V2 | 295.22 | 152.85 | 273.90 | 275.38 | 276.25 | 254.72 ± 57.61 |
| V3 | 237.07 | 244.77 | 275.52 | 297.15 | 296.20 | 270.14 ± 28.18 |

<a id="fixed-30"></a>

下表给出**同一批最终模型的固定 30 地形复评**，每个种子列对应总览图中的一个彩色点。

| 组别 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 五种子均值 ± SD |
|---|---:|---:|---:|---:|---:|---:|
| A | 274.37 | -47.61 | 272.49 | 283.55 | 274.10 | 211.38 ± 144.84 |
| E | 292.86 | 265.18 | 306.03 | 283.43 | 275.97 | 284.70 ± 15.65 |
| B | 277.47 | 293.91 | 263.81 | 266.66 | 306.01 | 281.57 ± 18.05 |
| C | 282.91 | 224.15 | 54.07 | 284.30 | 273.47 | 223.78 ± 98.02 |
| F | 294.87 | 295.22 | 263.10 | 216.92 | 290.90 | 272.20 ± 33.66 |
| D | 281.24 | -81.44 | 250.78 | 283.69 | 288.37 | 204.53 ± 160.54 |
| P2 | 271.57 | 288.46 | 241.12 | 277.62 | 263.77 | 268.51 ± 17.77 |
| P3 | 258.01 | 287.65 | 255.02 | 312.81 | 287.68 | 280.23 ± 23.98 |
| P4 | 275.92 | 293.33 | 289.10 | 288.25 | 294.57 | 288.23 ± 7.39 |
| P4_entropy_0001 | 244.59 | 244.23 | 272.85 | 260.60 | 263.12 | 257.08 ± 12.44 |
| V2 | 293.76 | -107.45 | 257.85 | 270.83 | 282.27 | 199.45 ± 172.08 |
| V3 | 278.53 | 269.52 | 293.53 | 285.01 | 294.78 | 284.27 ± 10.58 |

## 2,000 次更新的学习曲线

![12 组学习曲线、种子间误差、各组平均训练分钟数，以及滑动平均示例](Walker_ablation_learning_curves.png)

五个对照面板共用坐标范围，P4 等基准组在相关面板重复展示。右下角放大 P4、seed 3 的最后 100 次更新，灰线显示逐次原值，蓝线显示滑动平均，阴影标出第 2,000 个点的窗口。

1. 对每个训练种子，读取第 1～2,000 次更新后的单回合回报。step 0 是尚未更新时的基线，单独保留在日志里。
2. 对每个种子分别做靠右对齐的 50 次滑动平均。横坐标 50 取第 1～50 次；51 取第 2～51 次；2,000 取第 1,951～2,000 次。每条曲线有 1,951 个完整窗口。
3. 在同一更新次数上，对五个种子的滑动均值求平均得到实线，阴影为该实线加减一个跨种子样本标准差（`ddof=1`）。总览图中的横向误差线则来自五个最终模型的固定地形复评。
4. 每个运行的时长用 TensorBoard 中 step 2000 与 step 0 的评估记录时间戳之差除以 60，再对五个种子取平均。它包含期间的采样、更新和逐次评估；计时到末次在线评估为止。两进程并行时，各自记录本运行的经过时间，图例单位为分钟/种子。

## 共有参数

| 项目 | 全部 12 组的取值及含义 |
|---|---|
| 环境与设备 | 普通版 `BipedalWalker-v3`，24 维观测，4 维连续动作，动作各维在 [−1,1]。CPU，每个训练进程 1 个 PyTorch 计算线程；`normalize_obs=False`，使用环境给出的观测。 |
| 训练预算 | 2,000 次更新，每次所有环境合计 `horizon=2048` 步。V3 把同样的 2,048 步分到八个环境。 |
| Actor 与 Critic | 各两层、每层 128 单元、ReLU；dropout 为 0，关闭 LayerNorm。四个动作维度各有一个全局可学习的 `log_std`，初值 0（std=1），前向限制在 [−10, 2]。 |
| 优化器 | Adam，Actor/Critic 初始学习率均为 0.0003，β=(0.9, 0.999)，两者分别做梯度范数裁剪，上限 0.5。 |
| PPO 更新 | 比率裁剪 `clip_epsilon=0.2`，`K_epochs=6`，`mini_batch_size=256`。每个 epoch 打乱这一批的样本，2,048 / 256 × 6 = 48 个小批更新。使用普通 PPO 目标。 |
| 价值与优势 | 折扣 γ=0.99，GAE λ=0.95，优势标准化开启，Critic 用均方误差，`value_loss_coef=1`。 |
| 评估频率 | 按迭代预算运行，实际生效的是 `iteration_eval.interval=1`，每次更新后评估 1 回合。`PPO.eval_interval=5` 对应按回合训练入口。 |
| 训练与复评种子 | 每组训练 seed 0～4；最终模型各复评 30 回合（91000～91029）。总览和学习曲线均以相同五个训练种子配对。 |

## 六个变化参数与控制变量

图中“环境 × 步数”的第二个数由总预算 2,048 除以环境数得到。下表的“无”对应配置值 `None`。

图中浅色底标出相对指定对照组改变的参数。E 对 A、B 对 E、C 对 A、F 对 C、D 对 F；P2 和 P3 各对 B、P4 对 P2；P4 加熵和 V2 各对 P4、V3 对 V2。

| 组别 | 学习率衰减 | ent_weight | 高斯均值 tanh_mean | 采样后动作 tanh_action | 环境数 × 每环境步数 | gae_segment_steps |
|---|---|---:|---|---|---|---|
| A | 关 | 0.01 | tanh | clip | 1 × 2048 | 无 |
| E | 关 | 0.001 | tanh | clip | 1 × 2048 | 无 |
| B | 关 | 0 | tanh | clip | 1 × 2048 | 无 |
| C | 开 | 0.01 | tanh | clip | 1 × 2048 | 无 |
| F | 开 | 0.001 | tanh | clip | 1 × 2048 | 无 |
| D | 开 | 0 | tanh | clip | 1 × 2048 | 无 |
| P2 | 关 | 0 | 线性 | clip | 1 × 2048 | 无 |
| P3 | 关 | 0 | tanh | tanh | 1 × 2048 | 无 |
| P4 | 关 | 0 | 线性 | tanh | 1 × 2048 | 无 |
| P4_entropy_0001 | 关 | 0.001 | 线性 | tanh | 1 × 2048 | 无 |
| V2 | 关 | 0 | 线性 | tanh | 1 × 2048 | 256 |
| V3 | 关 | 0 | 线性 | tanh | 8 × 256 | 256 |

- **学习率。** 固定组全程为 0.0003。衰减组按本批采样前已完成的训练环境步数计算，Actor/Critic 同步。以 B=262,144 步为单位，前 1B 保持初值，1B～1.9B 线性降到 0.00003，保持到 9B；9B～12B 线性降到 0.000003，保持到 16B。本次 4,096,000 步在 16B=4,194,304 步之前结束。比较 A/C、E/F、B/D 分别固定同一熵系数。
- **熵系数。** 在 PPO 代理目标上加 `ent_weight × H`。H 取原始四维独立高斯的熵，各维求和后对小批取平均。A/E/B 固定学习率比较三个系数；C/F/D 在衰减学习率下重复比较；P4 与 P4_entropy_0001 只差熵系数。
- **两处动作变换。** 假设网络输出 z，`tanh_mean` 决定均值 μ 为 tanh(z) 或 z。训练时先采样 u～Normal(μ,σ)，`tanh_action` 决定执行 tanh(u) 或 clip(u,−1,1)，更新时保存并使用原始 u。确定性评估用 μ 代替 u。B/P2 或 P3/P4 只改均值，B/P3 或 P2/P4 只改执行变换。B/P4 同时改了两处。
- **环境数与 GAE 切段。** P4 用单环境采 2,048 步，按回合及采样批次边界处理 GAE。V2 在相同单环境轨迹上每 256 步额外切一次 GAE，非终止段末用末状态估值 bootstrap，环境继续走。V3 的八个环境各贡献一段 256 步。P4/V2 检验额外切段，V2/V3 在相同总步数和段长下检验由一个或八个环境提供轨迹的影响。

### 图中各项设置参考了谁？

下表将图中的组合对应到具体代码。表里的「本地参考」指 `MODDPG-HMES/single_env`；项目中实际运行的超参数以各批次的 `protocol.json` 为准。

| 图中的设置 | 实验来源与对应实现 |
|---|---|
| **均值与执行动作：A～F、P2、P3、P4** | **A～F** 沿用 FreeRL 原 PPO：高斯均值取 tanh(z)，抽样后 clip 到动作范围。**P2** 改用线性均值并保留 clip，与 SB3 普通连续 PPO 的两步处理对应。**P4** 对照本地参考的 `get_policy_mean` 和 `convert_action_for_env`：用线性输出作为高斯均值，保存原始样本 u 和它的 log_prob，送入环境时才取 tanh(u)。ElegantRL 上游的 `ActorPPO.get_action` 与 `convert_action_for_env` 有相同的这两步。**P3** 是本实验的交叉组合，保留 FreeRL 的 tanh 均值，只替换执行动作的变换。P4 加熵、V2、V3 都沿用 P4 的动作处理。[FreeRL 基线](../../PPO2.py) · [SB3 均值输出层](https://stable-baselines3.readthedocs.io/en/v2.4.1/_modules/stable_baselines3/common/distributions.html#DiagGaussianDistribution.proba_distribution_net) · [SB3 采样与 clip](https://stable-baselines3.readthedocs.io/en/v2.4.1/_modules/stable_baselines3/common/on_policy_algorithm.html#OnPolicyAlgorithm.collect_rollouts) · [ElegantRL 的 ActorPPO](https://github.com/AI4Finance-Foundation/ElegantRL/blob/master/elegantrl/agents/AgentPPO.py) |
| **GAE：回合、整批与额外切段** | P4 等单环境未额外切段的组沿用 FreeRL 的 GAE。回合结束时停止递推，时间截断用 reset 前末状态估值；整批采满且回合仍在继续时，从末状态价值 bootstrap。SB3 的 `collect_rollouts` 与 `compute_returns_and_advantage` 可以逐项对照。本地参考 `gym_benchmark/run_comparison.py` 采用 **8 环境 × 128 步**，每条轨迹在自己的段尾 bootstrap。**V2/V3 的 256 是本实验选的**：为了保持 2,048 步的总预算，V3 取 2,048 / 8 = 256，V2 在单环境中也每 256 步切段以作对照。[GAE 原论文](https://arxiv.org/abs/1506.02438) · [SB3 的 GAE 递推](https://github.com/DLR-RM/stable-baselines3/blob/v2.4.1/stable_baselines3/common/buffers.py) · [SB3 的时间截断处理](https://stable-baselines3.readthedocs.io/en/v2.4.1/_modules/stable_baselines3/common/on_policy_algorithm.html#OnPolicyAlgorithm.collect_rollouts) |
| **学习率：固定与衰减** | 固定组沿用 FreeRL 的 Adam 和 0.0003；SB3 发布的 Walker 模型也报告固定 0.0003。**C、F、D** 的两次降档及 16B 后的尾段公式直接复现本地 `gym_benchmark/train_long.py::learning_rate`，在 Walker 代码中对应 `reference_learning_rate`。这些分段边界由本地 benchmark 给定。[共享配置](../../config.py) · [本实验的分段函数](PPO2_walker.py) · [SB3 Walker 的学习率配置](https://huggingface.co/sb3/ppo-BipedalWalker-v3/blob/main/config.yml) |
| **熵系数：0.01、0、0.001** | **0.01（A、C）** 沿用 FreeRL 的基线。本地参考的算法类也有 0.01 回退值，但其 Walker benchmark 实际显式设为 **0**，SB3 的公开 Walker 配置也为 **0**。**0.001（E、F、P4 加熵）** 是本实验补测的数值；Beachcities 的 SB3 Walker 模型卡报告同值。熵的计算可对照 ElegantRL 的 `ActorPPO.get_logprob_entropy`：取原始高斯各维熵之和。各系数组只改变本项目目标中的权重。[FreeRL 共享配置](../../config.py) · [ElegantRL 高斯熵实现](https://github.com/AI4Finance-Foundation/ElegantRL/blob/master/elegantrl/agents/AgentPPO.py) · [SB3 Walker 配置](https://huggingface.co/sb3/ppo-BipedalWalker-v3/blob/main/config.yml) · [Beachcities 模型卡](https://huggingface.co/beachcities/ppo-BipedalWalker-v3-A100-SOTA) |

本地参考实现可从这三个文件核对：[PPO 的动作与熵](../../../../../explore/MODDPG-HMBES/MODDPG-HMES/single_env/algorithms/PPO.py)、[Walker 的采样段长与熵系数](../../../../../explore/MODDPG-HMBES/MODDPG-HMES/single_env/gym_benchmark/run_comparison.py)、[分段学习率日程](../../../../../explore/MODDPG-HMBES/MODDPG-HMES/single_env/gym_benchmark/train_long.py)。这三个相对链接按当前工作区与参考仓库的目录布局解析。

#### ElegantRL 的 Walker 示例和本地 benchmark 分别设置了什么？

| 来源 | 每个采样进程的环境数 × 每环境采样步数 | Actor / Critic 学习率 | 熵系数 |
|---|---|---|---:|
| ElegantRL 在线 Walker 单环境示例 | 1 × 4,800（`max_step * 3`） | 固定 0.0001 | 0.02 |
| ElegantRL 在线 Walker 向量环境示例 | 8 × 1,600（`horizon_len = max_step`） | 固定 0.0002 | 0.02 |
| 本地 `gym_benchmark` 的 Walker 对比 | 8 × 128 | 固定组 0.0003；衰减组从 0.0003 开始，按训练环境步分段下降 | 0 |

前两行对应官方 `examples/demo_A2C_PPO.py` 的两个 BipedalWalker 函数。这里的 `num_envs` 是每个采样进程里的环境数，`horizon_len` 是每个环境连续采多少步。仓库早期版本也有向量 Walker 示例，其中环境数为 4；表内采用本次核对的在线示例取值。[ElegantRL 在线 Walker 配置](https://raw.githubusercontent.com/AI4Finance-Foundation/ElegantRL/master/examples/demo_A2C_PPO.py) · [早期版本的 Walker 配置](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e3fd46e6a8696020ff77ee8a288e7e53f0/examples/demo_A2C_PPO.py)

**采样和 GAE。** ElegantRL 的普通 PPO 已提供向量环境采样，并在 `get_advantages` 中按环境保留各自的末状态估值和优势，沿时间维倒序计算。V3 只沿用「每个环境各提供一段轨迹、GAE 在各段边界切开」的思路。它在同一训练进程中维护 8 个独立的普通 Gym 环境，先在环境 0 连采 256 步，再切到环境 1，依次采到环境 7。每一步 Actor 只接收 1 个状态；收满 2,048 步后合并更新。此实验没有使用 VectorEnv 接口或 8 状态批量推理。V2 则让单环境采满 2,048 步，在同一批内部独立设置 256 步的 GAE 边界。这是本实验单独加入的对照。[ElegantRL 的向量采样和优势计算](https://github.com/AI4Finance-Foundation/ElegantRL/blob/master/elegantrl/agents/AgentPPO.py)

**学习率。** 上面两个 ElegantRL Walker 示例各自给普通 PPO 设置一个固定学习率。本地核对的 ElegantRL 版本中，多智能体 MAPPO 另有 `lr_decay(episode, episodes)`，对 Actor 与 Critic 调用线性衰减。我们 C/F/D 所用的 1B、9B、12B、16B 边界及尾段公式，直接来源是本地 `train_long.py` 的 `learning_rate` 函数；在核对的官方普通 PPO 和 Walker 示例里未找到同一套日程。[ElegantRL MAPPO 学习率接口](https://github.com/AI4Finance-Foundation/ElegantRL/blob/24228304867bdc80165de435a598ef90b1893598/elegantrl/agents/AgentMAPPO.py) · [本地分段学习率函数](../../../../../explore/MODDPG-HMBES/MODDPG-HMES/single_env/gym_benchmark/train_long.py)

## 数据来源与重画

- [五种子实验协议](logs/walker_5seeds_20261203-161237-469065/protocol.json) 与 [逐模型记录](logs/walker_5seeds_20261203-161237-469065/jobs/) 包含 11 组。有些模型由[早期筛选批次](logs/walker_ablation_20261202-203515-545426/)或基线批次复用；总览中每种配置的每个种子只计一次。早期另行确认用的 94000～94029 与本图的复评种子分开。
- [P4 熵实验协议](logs/walker_p4_entropy_0001_20261204-123922/protocol.json) 与 [逐模型记录](logs/walker_p4_entropy_0001_20261204-123922/jobs/) 补充第 12 组。每个 job 的 `checkpoint` 指向实际模型，其目录内的 TensorBoard 事件提供逐次回报和时间戳。
- [训练与复评入口](train_walker_ablation.py)、[PPO 与分段学习率实现](PPO2_walker.py)、[共享配置](../../config.py)、[总览绘图脚本](plot_walker_overview.py)。

从仓库根目录在 `myofrl` 环境执行下列命令，脚本读取现有 60 个运行，校验评估步数、地形和回报，生成本文的两张图。

```powershell
python PPO_reconstruct_file/experience/walker/plot_walker_overview.py
```

