# P4 单因素消融

## Seaquest 中断原因复核与 Humanoid 学习率对照

[10 组补实验进度](../logs/sea_humanoid_20261213_1652/progress.md) · [实验清单](../logs/sea_humanoid_20261213_1652/plan.json) · [结果与训练曲线](../logs/sea_humanoid_20261213_1652/summary.md) · [LunarLander 先前复核](../logs/lunar_kl_20261213_1627/diagnosis.md)

本批次保持每次 2,048 步，共 2,442 次更新。最终权重在 91000–91029 逐回合评估。10 个独立训练进程各用 1 个 CPU 计算线程。旧结果只读。

- Seaquest 三个 CNN84 任务按原种子 0、1、2 从头重放。清单中的 `kl_reference` 指向各自原训练目录，`experiments/train_followup.py` 只为带这个字段的 Seaquest 任务加载 [诊断代码](../components/seaquest_kl.py)。同一 Actor 前向结果计算旧版 KL 和修正值。旧版出现非有限值时保存完整分布，首次再保存整批状态和模型。核对旧日志全部标量及首个异常位置，并用双精度复算各个异常批次。旧版 KL 不参与优化和调度。
- Humanoid 的 `ObsRMS_AdaptiveKL` 补种子 3、4。新对照 `ObsRMS_LR4e-5` 使用种子 0–4，固定 Actor 学习率为 0.00004，接近原自适应组合三个种子全程学习率的中位数。Critic 保持 0.0003。两组都在第 488 和 2,442 次更新固定复评。对照表按相同训练种子计算差值，固定学习率只检验这一个取值。

## 12 月 13 日五环境复验

[调参依据与公式](../docs/PPO_task_guide.md) · [本轮清单](../logs/followup_20261213-001228/plan.json) · [作业状态](../logs/followup_20261213-001228/batch.log) · [自动更新的结果表与图](../logs/followup_20261213-001228/summary.md) · [逐种子 CSV](../logs/followup_20261213-001228/ppo_summary.csv)

本轮有 65 组完整新训练，另有 6 组短重放。复用 24 份已完成的对照，不写入旧目录。每个进程只跑一个种子的一组配置，同时最多 9 个进程，每个进程用 1 个 CPU 计算线程。下表只列新训练，标注“补齐”的两组使用种子 3、4，与历史种子 0、1、2 合并。其余配置使用 0、1、2。固定复评配对差只在相同训练种子间计算。

| 环境 | 更新次数 | 新训练 | 方法 |
|---|---:|---:|---|
| LunarLander-v3 | 500 | 16 | 补齐 P4 和 ObsRMS，另测 AdaptiveKL、ObsRMS_AdaptiveKL、ActorHead、AdamEps |
| BipedalWalker-v3 | 2,000 | 15 | Std05、LogStdM1、AdaptiveKL、ActorHead、AdamEps |
| Humanoid-v5 | 2,442 | 25 | 补齐 P4 和 ObsRMS，另测 Std05、LogStdM1、AdaptiveKL、ObsRMS_Std05、ObsRMS_AdaptiveKL、ActorHead、AdamEps |
| MiniGrid-MultiRoom-N6-v0 | 1,465 | 6 | CountGlobal、AdaptiveKL |
| ALE/Seaquest-v5 | 2,442 | 3 | CNN84，复用 benchmark 的 84 像素 PPO 作为 P4 对照 |

- Std05 将连续动作初始标准差从 1 改为 0.5，LogStdM1 将初始 log_std 设为 −1，标准差约 0.368。后续仍可学习。ActorHead 仅对策略输出层用增益 0.01 的正交初始化和零偏置。AdamEps 仅把 Adam 的 ε 从 10⁻⁸ 改为 10⁻⁵。
- AdaptiveKL 在整次更新结束后，用同一批状态测 KL(旧‖新)。连续动作先加总各维 KL，再对状态求均值。若 KL > 0.02，下次 Actor 学习率除以 1.5，若 0 < KL < 0.005，乘以 1.5，限制在 [10⁻⁵, 10⁻³]。Critic 仍为 0.0003。带 ObsRMS 前缀的方法与已开 ObsRMS 的组对照，其余默认和 P4 对照。
- CountGlobal 与 Count 比较。沿用 0.05/√N 的内在奖励，只更改计数表的生命周期。将可见网格和朝向的二值向量无损压位，每个训练种子独享计数，跨回合保留，随权重保存。评估不计数。沿用 3,000,320 步，未直接提高到论文的 1,000 万步。
- CNN84 使用 [独立卷积编码器](../components/seaquest_cnn.py)，策略与价值各一套，通道数 16、32、32，保留两层 128 单元 MLP。仍用 4×84×84 灰度输入和原生奖励。关闭最佳模型额外导出 10 局原始像素轨迹的选项，三项正式评估不变。
- TensorBoard 增加整次更新后的解析 KL、抽样近似 KL、比率越界比例、原分布熵、更新前价值解释方差、平均裁剪前梯度范数和本轮 Actor 学习率。连续策略另记录各维 σ 和采样动作经 tanh 后绝对值大于 0.95 的分量比例。固定种子复评和训练外部奖励分开。
- 第 488 次更新是 999,424 步。新 Humanoid 训练另存这次的权重与固定 30 回合复评。已有 P4、ObsRMS 各三个种子缺这次权重，故按原配置独立重放至 488 次，再核对原始在线曲线逐点一致性。通过后计入 `humanoid_488.csv`。这 6 个任务不进入最终 2,442 次的结果表。

在 trick 根目录用 `..\benchmark\.venv\Scripts\python.exe experiments/train_followup.py --workers 9` 生成新清单并校验旧配置。运行 `..\benchmark\.venv\Scripts\python.exe experiments/train_followup.py --run logs/Followup/<时间戳>` 启动一次。已有 jobs 目录的队列会拒绝重复启动。每次有任务结束后自动汇总。也可用 `..\benchmark\.venv\Scripts\python.exe analysis/report_followup.py logs/Followup/<时间戳>` 重画正式结果。汇总只纳入已写出 ppo_metrics.json 的完整训练。批次运行时请保持代码与主配置不变，后续进程将在启动时导入它们。

## 首轮与激活函数补训

实验使用 trick 根目录的 [PPO2.py](../PPO2.py)。P4 基础参数读取 [主配置](../../../config.py)，各组开关见 [trick_config.py](../trick_config.py)，环境预算见 [experiment_config.py](../experiments/experiment_config.py)。训练种子为 0、1、2，同一训练种子在同一环境内配对比较。

在 trick 根目录运行 `..\benchmark\.venv\Scripts\python.exe train_tricks.py --workers 6`。可用 `--env LunarLander-v3` 单独运行某个任务。首轮按下表完成 57 组，四个环境分别补了 3 组 Tanh，共 69 组。

2026 年 12 月 12 日两轮均已结束。[三项回报、配对差和分析](../logs/comparisons/comparison_1211234406_1212154952.md) · [ReLU 与 Tanh 回报](../logs/comparisons/learning_curves_activation_1211234406_1212154952_3seeds_1std.png) · [ReLU 与 Tanh 方差](../logs/comparisons/learning_curves_activation_1211234406_1212154952_3seeds_variance.png) · [全部方法回报](../logs/comparisons/learning_curves_1211234406_1212154952_3seeds_1std.png) · [全部方法方差](../logs/comparisons/learning_curves_1211234406_1212154952_3seeds_variance.png)

在 trick 根目录运行 `..\benchmark\.venv\Scripts\python.exe analysis/plot_ablation_curves.py --campaign 1211234406 --tanh-campaign 1212154952` 可从已有日志重画上述四张图。

用 `..\benchmark\.venv\Scripts\python.exe train_tricks.py --tanh-vs 1211234406 --workers 3` 单独补四个环境的 12 组 Tanh，并与首轮同种子 P4 的记录配对。每个环境完成后，补训目录中的 `analysis.md` 和 `comparison.png` 汇总两者的成绩。

| 环境 | 每种子更新次数 | 环境步数 | 首轮各跑三个种子的方案 |
|---|---:|---:|---|
| LunarLander-v3 | 500 | 1,024,000 | P4、ObsRMS、RewardRMS、Ortho、LinearLR |
| BipedalWalker-v3 | 2,000 | 4,096,000 | 同上 |
| Humanoid-v5 | 2,442 | 5,001,216 | 同上 |
| MiniGrid-MultiRoom-N6-v0 | 1,465 | 3,000,320 | P4、Ortho、LinearLR、Count |

## 对照保持哪些条件

首轮四环境总图可用 `..\benchmark\.venv\Scripts\python.exe analysis/plot_ablation_curves.py --campaign 1211234406` 复现。[均值和标准差阴影](../logs/comparisons/learning_curves_1211234406_3seeds_1std.png) · [样本方差曲线](../logs/comparisons/learning_curves_1211234406_3seeds_variance.png)

每次更新采 2,048 个环境步，每批打乱后训练 6 轮，小批 256。Actor 和 Critic 各自使用两层 128 单元 ReLU 网络，共用 Adam，但各有参数组。两者起始学习率均为 0.0003。GAE 使用 γ=0.99、λ=0.95，整批优势标准化，PPO 裁剪系数 0.2，熵系数 0。P4 对 Actor 和 Critic **分别**裁剪梯度范数到 0.5。连续动作使用线性高斯均值、tanh 后映射到动作范围；离散动作使用分类分布。保留 P4 的时间截断 bootstrap。

## 每个开关改了什么、适合在哪验证

| 方法与配置键 | 改动 | 要验证的问题 |
|---|---|---|
| Tanh · `PPO.activation` | 将 Actor 和 Critic 的两层隐藏激活从 ReLU 改为 Tanh，使用 P4 的初始化。输出头仍为线性，离散策略基于 logits 采样，连续动作仍沿用 P4 的执行变换。 | 在数值观测与局部独热观测上分别检验隐藏激活的影响。 |
| ObsRMS · `obs_rms` | 按观测维度维护运行均值和方差，标准化后裁到 ±10。训练时把当时转换过的观测存进 rollout，评估冻结统计量。统计量在 Actor 的 state dict 内。 | Humanoid 包含不同量纲的物理量，最值得先看。Walker 和离散动作的 LunarLander 同样具有数值观测，可以检验收益是否取决于输入尺度。MiniGrid 使用局部独热观测，跳过本组。 |
| RewardRMS · `reward_rms` | 用折扣累计奖励的运行标准差除单步奖励，裁到 ±10，回合边界重置累计值。Critic 保存运行统计。超时 bootstrap 在缩放之后加入，所有评估和训练回合日志使用环境原始奖励。 | 检验密集奖励量级对 Critic 学习的影响。对于长时间只采到零奖励的 MultiRoom，奖励缩放无法生成首次到达目标的轨迹。 |
| Ortho · `orthogonal` | 正交初始化，隐藏层增益 √2，Actor 输出层 0.01，Critic 输出层 1，线性层偏置为零。 | 作为一个常见的初始化方案，考察初始动作分布对连续控制与离散探索的影响。本组不能单独归因于 Actor 输出增益。 |
| LinearLR · `linear_lr` | 已完成 k 次更新时，下一批的 Actor 和 Critic 学习率均为初值 × (1−k/N)，k 从 0 到 N−1。 | 前期保持较大步长，后期逐渐缩小，检查能否减少后期回报下降；对探索起步晚的任务也可能过早减慢学习。 |
| Count · `count_beta` | 仅在 MultiRoom 的训练奖励加 0.05 / √N。N 是本回合到达同一局部独热观测及朝向的次数。每次 reset 清空计数；策略看不到地图坐标。 | 稀疏奖励与部分可观测探索。同一观测可能对应不同房间，旋转也可能带来新观测。用外部任务回报判断有没有真正走到终点。 |

Adam ε、初始动作标准差、价值损失权重、网络宽度都沿用 P4；本轮没有把它们混入其他组。LSTM、RIDE、Symlog 和分布式价值预测涉及不同的记忆、探索或价值建模机制，可在出现相应瓶颈后另开对照。

连续控制中的预处理和初始化可参考 [Andrychowicz 等的消融研究](https://arxiv.org/abs/2006.05990) 与 [CleanRL 连续 PPO 实现](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)。新增的 [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) 提供四种离散推力动作，需要联合控制落点、平移速度和着陆姿态。

## 如何判断保留哪些方法

每次更新后在独立环境确定性测 1 回合；最终模型在种子 91000–91029 各测一回合。主要读数是同一训练种子下该方法相对 P4 的固定 30 回合原始回报差，辅看末次在线回报和末 50 次在线回报均值。30 个评估回合共享同一份权重，训练重复数仍是 3。

每个环境跑完后，`analysis.md` 展示均值、跨种子样本标准差、三个配对差和平均训练分钟数。`comparison.png` 把各方案叠放在同一张图上，每种子先取最近至多 50 次更新的均值，阴影为跨种子的一个样本标准差。`logs/comparisons/comparison_*.md` 在环境完成后更新跨任务对照。

同一环境的三个配对差都为正，且末 50 次均值也提高时，列为该环境的复验候选。大小仍要结合该环境的实际回报尺度判断；新增种子复验后再考虑修改默认配置。MultiRoom 如果 P4 与某分支都得零分，这组只能说明该预算下没有观察到外部奖励收益。
