# PPO 单环境测速，什么时候值得把更新放到 GPU？

[打开交互测速报告](index.html)

同一个策略每次只用一个环境，逐步执行动作，收齐 2,048 步再一起更新。要选设备，先看两段时间各占多少。**单步推理很轻、整批更新很重**时，混合模式最有机会胜出。

[各环境与网络规模的完整计时表](results/tables.md) · [三次计时汇总](results/summary.csv) · [首轮原始数据](results/raw.csv) · [五环境复测](results/recheck/raw.csv) · [设备信息](results/machine.json)

这次测了 8 个环境、39 组环境与网络组合，共 351 次计时和 90 次复测。按单次迭代中位耗时，混合模式在 27 组最快，CPU 在 10 组最快，GPU 在 2 组最快。各组由本次选定的网络规模决定。

本文用 **P4** 指 FreeRL 的默认 PPO 基线。低维观测配两层 128 单元的全连接网络时，建议先用 CPU。默认 TCN 和 Seaquest 优先试混合模式，特别宽的网络值得再测纯 GPU。

## 1. 怎样使用

[配置与启动](#device-config) · [逐步对照](#device-steps) · [数据流](#device-flow) · [加速开关](#device-speed) · [如何选设备](#device-choice) · [源码入口](#device-code)

<a id="device-config"></a>

### 1.1 配置与启动

**先选设备，再决定是否开启 CPU 加速。** 普通 PPO 在 [config.py](../../config.py) 的 `PPO_COBFIG` 中设置这三项。

```python
'device_mode': 'cpu',  # 'cpu'、'hybrid'、'cuda' 三选一
'cpu_threads': 1,      # 每个训练进程内，PyTorch 在 CPU 上计算时使用的线程数
'use_speed': True,     # 在支持的 CPU 运算上启用加速
```

| 配置 | 采样与评估推理 | GAE 与梯度更新 | 持有的模型 |
|---|---|---|---|
| `cpu` | CPU | CPU | 一份 CPU 模型 |
| `hybrid` | CPU | GPU | 一份 GPU 学习模型和一份冻结参数的 CPU 采样副本 |
| `cuda` | GPU | GPU | 一份 GPU 模型 |

三个模式都在 CPU 上模拟本文的 Gymnasium 环境。文中的“纯 GPU”指网络推理和学习都使用 GPU。选择 `cuda` 或 `hybrid` 时必须有可用的 CUDA 设备，否则启动时报错。混合模式还要求 `dropout=0`，以便用采样时的参数和输入重算旧动作概率。

从仓库根目录运行下面的任一命令，可以在 Pendulum 上试 3 次更新。使用已安装项目依赖的 Python，命令行参数只覆盖这次运行。

```powershell
python PPO_reconstruct_file/PPO2.py --env Pendulum-v1 --iterations 3 --device-mode cpu
python PPO_reconstruct_file/PPO2.py --env Pendulum-v1 --iterations 3 --device-mode hybrid
python PPO_reconstruct_file/PPO2.py --env Pendulum-v1 --iterations 3 --device-mode cuda
```

在同一命令后加 `--no-use-speed` 可关闭共享加速，加 `--use-speed` 可显式开启。[TCN 批量入口](../tcn_ppo/README.md)在 `prepare` 时指定模式，续训沿用原计划。这里的短跑包含评估和存盘，复现文中计时请用第 6 节的脚本。

`cpu_threads`、`num_envs` 和 `workers` 分别控制每个进程的 PyTorch CPU 计算线程数、一个策略同时采样的环境数、并发训练的独立策略数。本文测速固定为一个训练进程、一个环境、一个计算线程，未启用 CUDA Graph 或自动混合精度。

<a id="device-steps"></a>

### 1.2 一次 PPO 迭代，哪些操作在哪个设备执行？

以 [普通 P4](../../PPO2.py) 为例。先收集 2,048 步，再用同一批样本更新 6 轮，每轮分成 8 个大小为 256 的小批。**一次迭代包含 48 次优化器更新。** 表中箭头表示跨设备传输的方向。

| 执行顺序 | 操作 | `cpu` | `hybrid` | `cuda` |
|---|---|---|---|---|
| 初始化 | 创建环境、设种子、调用 `reset()` | CPU | CPU | CPU |
| 初始化 | 放置学习端 Actor、Critic，绑定 Adam | CPU | GPU，另建 CPU 采样副本 | GPU |
| 每次重置 | 将首帧观测交给策略网络 | CPU | CPU | CPU → GPU |
| 每个环境步 | Actor 前向，得到离散 logits 或高斯均值与标准差 | CPU | CPU | GPU |
| 每个环境步 | 按分布采样，连续动作执行前做 tanh | CPU | CPU | GPU |
| 每个环境步 | 转为环境动作，离散取整数，连续映射到动作范围 | CPU | CPU | GPU → CPU 后转换 |
| 每个环境步 | 环境执行 `step()`，返回下一观测、奖励和结束信号 | CPU | CPU | CPU |
| 每个环境步 | 包装器将下一观测、奖励和结束信号转为采样端张量 | CPU | CPU | CPU → GPU |
| 仅时间截断 | 在 reset 前对末观测估值，给训练奖励补入 γV | CPU | CPU | GPU |
| 每个环境步 | 缓存状态、变换前动作、训练奖励和掩码 | CPU | CPU | GPU |
| 采满一批 | 组装训练批，估计批末的 `last_value` | CPU | CPU | GPU |
| 更新前 | 用旧 Actor 整批计算已采动作的 `old_log_probs` | CPU | CPU 采样副本 | GPU |
| 更新前 | 将训练批、旧对数概率和批末价值交给学习端 | 留在 CPU | CPU → GPU | 留在 GPU |
| 更新前 | 用 Critic 整批计算训练状态的 V(s) | CPU | GPU | GPU |
| 更新前 | 计算 TD 残差、倒序递推 GAE、生成价值目标 | CPU | GPU | GPU |
| 更新前 | 标准化 Actor 使用的优势 | CPU | GPU | GPU |
| 每轮 | 生成打乱样本顺序的索引 `torch.randperm` | CPU | CPU | CPU |
| 每个小批 | 取出训练张量，计算新对数概率、概率比和裁剪策略损失 | CPU | GPU | GPU |
| 每个小批 | Critic 前向与价值损失 | CPU | GPU | GPU |
| 每个小批 | 反向传播，分别裁剪 Actor 和 Critic 梯度 | CPU | GPU | GPU |
| 每个小批 | Adam 更新参数与动量 | CPU | GPU | GPU |
| 全部小批完成 | 让采样端使用更新后的策略 | 共用模型 | GPU → CPU，同步参数和缓冲区 | 共用模型 |
| 在线评估 | 第 0 次更新前和每次更新后，确定性选动作 | CPU | CPU | GPU |
| 训练结束 | 保存最终权重，有最佳模型时用最佳权重另评 10 回合 | CPU | CPU | GPU |
| 生成报告 | 加载最终权重，在固定 30 个种子上确定性选动作 | CPU | CPU | GPU |

**阅读上表时需要注意的三点**

1. **末状态估值与整批估值的设备分配**<br>
    普通 P4 在时间截断或采满一批时，用采样端的 Critic 估计末状态价值。更新前，由学习端的 Critic 计算整批状态的 V(s)。在混合模式下，前者用 CPU，后者用 GPU。回合结束时，两种掩码都置零。时间截断时，P4 已将折扣后的末状态价值加到训练奖励中，计算 GAE 时无需再加一次。真正终止时无需补入价值。
2. **不同时序网络的数据缓存与复用**<br>
    [跨步时序 PPO](../temporal_ppo/PPO2.py) 在采样时就记录了动作的旧对数概率、状态价值和读入当前观测前的记忆。混合模式下，这些数据随整批样本传到 GPU，计算 GAE 时可直接复用已有的状态价值。固定窗口 TCN 则需要为每条样本传输完整的历史窗口。
3. **训练与评估的动作选择及计时范围**<br>
    训练时从策略分布中采样动作。对于连续动作，P4 保存原始高斯样本来计算对数概率，环境执行经过 tanh 变换和范围映射的动作。评估时，连续策略对高斯均值做同样的变换，离散策略选择概率最大的动作。评估与采样使用同一台设备进行推理。第 2 节的测速不计入评估用时。

<a id="device-flow"></a>

### 1.3 三种模式的数据流

**CPU 模式**只维护一份模型，采样与更新共用参数。

```text
CPU  环境交互与策略采样，累计 2,048 步
  ↓
CPU  旧对数概率、价值估计、GAE
  ↓
CPU  48 次梯度更新 → 评估新策略 → 下一批采样
```

**混合模式**按批次切换设备。CPU 采完一批，GPU 完成学习，再把新参数交回 CPU。

```text
CPU  采样 2,048 步 → 批末估值、旧对数概率
  │
  ↓  训练批和统计量送入 GPU
GPU  整批 V(s) → GAE → 48 次梯度更新
  │
  ↓  参数和缓冲区送回 CPU
CPU  评估新策略 → 下一批采样
```

如果启用了观测标准化或奖励缩放，采样期间累积的均值、方差等统计量也要在更新前同步到学习模型。Adam 的状态始终留在学习端。CPU 不在 GPU 更新期间并行采集下一批数据。

**纯 GPU 模式**的网络和训练张量都在 GPU，环境仍在 CPU。每个环境步都要传动作和观测。

```text
CPU → GPU  观测、奖励、结束信号
GPU → CPU  策略采样后传回动作
  ↓        重复上述交互，累计 2,048 步
GPU        旧对数概率、价值估计、GAE → 48 次梯度更新
  ↓
GPU ↔ CPU  评估新策略 → 下一批采样
```

因此小网络即便更新很快，也可能把时间花在逐步等待环境和设备传输上。混合模式省去了这部分逐步往返，但要承担整批传输和模型同步的开销。

<a id="device-speed"></a>

### 1.4 `use_speed` 在三种模式下能加速什么？

`device_mode` 决定计算位置，`use_speed` 控制代码中额外实现的 CPU 优化。下表的“可用”表示设备满足条件，具体还取决于网络、数据类型和运行时校验。

| 优化项 | `cpu` | `hybrid` | `cuda` | 启用条件与范围 |
|---|---|---|---|---|
| Actor 主干和标准差缓存 | 可用 | 可用 | — | 支持该接口的网络，在同一段冻结权重的推理期间复用 |
| 动作采样 | 可用 | 可用 | — | 符合接口的 FP32 分类分布或对角高斯，校验通过后启用 |
| 环境动作转换 | 可用 | 可用 | — | 支持的离散或 Box 动作空间，包装器未改写转换逻辑 |
| GAE 逆序递推 | 可用 | — | — | CPU 上的 FP32 一维或二维张量，可与 NumPy 共享内存 |
| Adam 融合更新 | 可用 | — | — | 支持融合实现的 CPU Adam 参数组，未启用 foreach |
| TCN 卷积权重缓存 | 可用 | 可用 | — | [TCN 实现](../tcn_ppo/speed.py) 需开启 `cache_inference` 并通过检查 |
| LSTM 权重预处理 | 可用 | 可用 | — | [时序实现](../temporal_ppo/speed.py) 需开启 `fast_lstm`，运行时算子可用且结果一致 |

“—”表示该项 CPU 优化不参与，GPU 仍正常使用 PyTorch 的 CUDA 实现。普通 PPO 可以查看 `agent.speed.last_rollout_optimizations` 核对上一批实际启用的采样优化。比较开关效果时固定设备模式、网络和种子，单独改变 `use_speed`。

<a id="device-choice"></a>

### 1.5 如何选择设备

先看网络每步要算多少，再看每批要更新多少。下面给出本机的起测顺序。数字为每次迭代的秒数，具体条件见[完整计时表](results/tables.md)。同样的层数换了输入维度、环境或显卡，结论可能改变。

| 场景 | 建议先测 | 已测例子与判断依据 |
|---|---|---|
| 低维观测，普通两层 MLP | `cpu` | LunarLander 的 2 × 128 用 CPU 需 0.401 秒，混合需 0.479 秒。混合模式的更新阶段反而多用约 0.09 秒。 |
| MLP 加深或加宽，单步推理仍轻 | `hybrid` | 同一环境的 4 × 256 从 CPU 的 0.915 秒降至 0.693 秒。 |
| 大图像输入，展平为 MLP 或用 CNN | `hybrid` | Seaquest 的 4 × 84 × 84 输入下，MLP 和 CNN 相对 CPU 分别节省约 62% 和 68%。 |
| 24 帧因果卷积，4 个残差块、每块 32 通道 | `hybrid` | 本文 7 个非图像环境都更快。MultiRoom 从 CPU 的 6.264 秒降到 3.040 秒。 |
| 网络特别宽，CPU 逐步推理已经很慢 | 加测 `cuda` | LunarLander 的 2 × 4,096 MLP 用纯 GPU 需 4.735 秒，混合需 8.800 秒。4 块、256 通道的 TCN 也出现反转。 |
| LSTM 每次重算窗口或跨步保留状态 | 窗口先测 `hybrid`，跨步同时测 `cpu` | [另一次时序测速](../temporal_ppo/results/tables.md)中，LunarLander 的 32 维 LSTM 重算 24 帧时，CPU / 混合为 1.398 / 0.869 秒。跨步保留状态时为 1.272 / 1.306 秒。 |

**如果要同时训练多个种子，按计划的并发数再测一遍。** 单进程看一次迭代多少秒，多进程看同一时间里所有进程合计完成多少环境步。共享一张 GPU 时，显存和排队等待都可能改变排序。若只差几个百分点，先复测再决定是否切换。

<a id="device-code"></a>

### 1.6 关键代码在哪里

| 入口 | 什么时候调用 | 负责什么 |
|---|---|---|
| [`device_mode`](../../PPO2_utils.py#L24) | 读取配置或历史记录 | 校验模式名称。优先使用 `device_mode`，旧记录仅有 `use_gpu=False/True` 时按 `cpu/cuda` 读取。读取记录无需 CUDA。 |
| [`get_devices`](../../PPO2_utils.py#L32) | 创建环境包装器和 PPO | 检查 CUDA 是否可用，依次返回采样设备和学习设备。 |
| [`make_rollout_model`](../../PPO2_utils.py#L41) | 创建学习模型之后 | 同设备复用 `agent.P_model`，混合模式创建冻结参数的 `agent.rollout_model`。 |
| [`explore_env`](../../PPO2.py#L469) | 采集训练轨迹 | 在采样端选动作、处理终止与截断、组装训练批。 |
| [`prepare_update`](../../PPO2_utils.py#L78) | 每批首个梯度步之前 | 必要时调用 `sync_rollout_buffers` 和 `move_batch`，同步统计量、补算旧对数概率，将批次交给学习端。 |
| [`PPO_learn`](../../PPO2.py#L289) | 采满一批之后 | 计算 GAE 和价值目标，执行小批更新。 |
| [`sync_rollout_model`](../../PPO2_utils.py#L57) | 更新完成或加载权重后 | 将学习端参数和缓冲区同步到采样副本。外部脚本直接改写 `agent.P` 后，下一次采样前也应调用此函数。 |
| [`validate_resume`](../../PPO2_utils.py#L113) | 加载完整断点时 | 核对当前配置和保存的设备模式。完整续训保持原模式，不保证跨设备运行时的轨迹和权重逐位一致。 |

## 2. 各环境的实测结果

下表按**每种模式 3 个种子的单次迭代耗时中位数**比较，单位为秒。右栏为使用混合模式相对 CPU 节省的时间，负数表示更慢。普通 P4 默认两个 128 单元的隐藏层，TCN 组在它上面增加 4 个 32 通道的残差块。

| 环境 | 网络 | CPU | 混合 | GPU | 混合比 CPU 节省 |
|---|---|---:|---:|---:|---:|
| LunarLander-v3 | MLP | 0.401 | 0.479 | 2.205 | −19.4% |
| BipedalWalker-v3 | MLP | 0.646 | 0.723 | 2.860 | −11.9% |
| Humanoid-v5 | MLP | 0.971 | 1.020 | 2.991 | −5.0% |
| MiniGrid-MultiRoom-N6-v0 | MLP | 0.791 | 0.766 | 2.402 | +3.1% |
| MiniGrid-DistShift1-v0 | MLP | 0.774 | 0.736 | 2.352 | +4.8% |
| LunarLander-v3 | TCN | 2.521 | 1.891 | 4.064 | +25.0% |
| BipedalWalker-v3 | TCN | 2.827 | 2.234 | 4.767 | +21.0% |
| Humanoid-v5 | TCN | 4.239 | 2.801 | 5.160 | +33.9% |
| MiniGrid-MultiRoom-N6-v0 | TCN | 6.264 | 3.040 | 4.484 | +51.5% |
| MiniGrid-DistShift1-v0 | TCN | 8.283 | 3.433 | 5.827 | +58.6% |
| CartPole-v1 | MLP | 0.404 | 0.511 | 2.298 | −26.4% |
| CartPole-v1 | TCN | 2.941 | 2.145 | 4.828 | +27.1% |
| Pendulum-v1 | MLP | 0.416 | 0.532 | 2.710 | −27.9% |
| Pendulum-v1 | TCN | 2.681 | 1.859 | 5.163 | +30.7% |
| ALE/Seaquest-v5 | MLP84 | 6.221 | 2.371 | 3.106 | +61.9% |
| ALE/Seaquest-v5 | CNN84 | 8.042 | 2.604 | 3.864 | +67.6% |

- **普通 P4 优先用 CPU。** 两个 MiniGrid 环境节省不到 5%，单凭这点差距不建议在显卡繁忙时切换设备。Seaquest 虽然也可用 MLP，但每帧堆叠后的输入有 28,224 维，网络规模远大于其他任务。
- **P4 + TCN 优先用混合模式。** 七个非图像环境的 21 次配对均快过 CPU 和 GPU。时间节省最多的是 DistShift1。它和 MultiRoom 都输入 984 维编码，24 帧窗口进一步放大了批量卷积的计算量。
- **Seaquest 两个网络都优先用混合模式。** MLP84 约为 CPU 的 2.62 倍速，CNN84 约为 3.09 倍速。网络的训练回报需要单独验证。

![各环境每次迭代时间](results/environments.png)

## 3. 深度和宽度分别改变什么

LunarLander-v3 上单独扫描网络规模。MLP 的层数只计隐藏层，Actor 与 Critic 一起改变。TCN 只改变 Actor 的因果卷积分支，原有两个 128 单元的 MLP 隐藏层保持不变，Critic 只看当前观测。每个 TCN 残差块含两层因果卷积，个别块还有 1×1 投影。

![MLP 与 TCN 的加速分界](results/networks.png)

### 同样的宽度，加几层开始有收益？

- MLP 每层 128 个单元时，加到 **8 层**混合才首次比 CPU 快，节省 3.9%，仅赢 2/3 次。每层 256 个单元时，2 层多花 3.7%，**4 层**节省 24.3%，8 层节省 44.5%。每层 512 个单元时，**2 层**就节省 31.1%，8 层节省 72.8%。
- TCN 固定 32 通道时，1、2、4、6、8 个残差块分别节省 2.9%、15.3%、25.0%、28.5%、34.6%。8 块的混合迭代要 3.792 秒，仍比 4 块的 1.891 秒耗时约一倍。历史窗口固定 24 帧，继续加大膨胀率不会提供更多历史。这里增加层数只为测速。

例如 MLP 的 4×256 用 `cfg['PPO'].update(policy_mlp_layers=4, policy_mlp_dim=256)`。TCN 的 4×64 用 `cfg['TCN']['channels'] = [64] * 4`，同时启用 TCN。

### 哪种规模最适合混合模式？

如果既可以用 CPU 也可以用 GPU，合理的参照是**这两者中更快的那个**。按 `1 − 混合时间 / min(CPU 时间, GPU 时间)` 排序，下面两个配置在各自的扫描范围内优势最大。

| 网络 | 规模 | CPU 秒 | 混合秒 | GPU 秒 | 比更快的单设备节省 |
|---|---|---:|---:|---:|---:|
| MLP | **2×1,024** | 2.270 | 0.780 | 2.346 | **65.6%** |
| TCN | **4×64** | 4.760 | 2.744 | 4.445 | **38.3%** |

如果只和 CPU 比，节省最多的分别是 MLP 2×2,048（79.5%）和 TCN 4×256（76.4%）。后者的 CPU 计时波动较大，三次在 33.35–42.33 秒之间，全机 CPU 占用中位数为 39%，这个百分比只适合作量级参考。只看混合模式本身的绝对时间，则 MLP 2×128 和 TCN 1×32 最短。请先按任务需求选择网络，再选设备。

![固定深度、改变宽度时三种设备的单次迭代时间](results/crossover.png)

**混合没有一直超过纯 GPU。** 39 组中有 37 组混合对 GPU 三次全胜，另外两组三次全负。MLP 两层从 2,048 加宽到 4,096 时，混合从 1.540 秒变为 8.800 秒，GPU 从 2.331 秒变为 4.735 秒。TCN 四块从 128 加宽到 256 通道时，混合从 4.617 秒变为 9.316 秒，GPU 从 4.909 秒变为 5.402 秒。两组最宽网络里，单看混合采样耗时就已经超过了纯 GPU 完成整次迭代的时间。图中连线仅用于表示趋势，两个实测点之间的精确交点尚未测量。

### 为什么不能只按层数决定

把单次迭代拆成 `采样时间 + 更新阶段时间`。混合与 CPU 的策略推理都用 CPU。换成混合模式后，整批计算转到 GPU 节省的时间，需要足以抵消数据传输、GPU 调用和权重同步。下表用三个配置说明这个差别。

| 同一环境下的配置 | CPU 采样 | 混合采样 | CPU 更新 | 混合更新 | 主要差别 |
|---|---:|---:|---:|---:|---|
| LunarLander · MLP 2×128 | 0.310 | 0.294 | 0.091 | 0.185 | 小网络的更新耗时增加约 0.09 秒 |
| LunarLander · MLP 4×256 | 0.431 | 0.432 | 0.484 | 0.261 | 采样几乎没变，更新节省约 0.22 秒 |
| MultiRoom · TCN 4×32 | 2.246 | 2.218 | 4.000 | 0.741 | 更新节省约 3.26 秒 |

分项单位也是秒。各分项分别取中位数，和总用时的中位数可能略有不同。混合更新一栏包含整批旧概率计算和双向同步。

纯 GPU 仍需每一步把动作送回 CPU 环境，再把新观测交给 GPU。小网络单条输入的计算量小，逐步同步的成本很明显。网络足够宽时，CPU 每步都要读大量参数，混合模式还要在每批末同步权重。这一成本会改变设备排序。向量采样、不同的环境步耗时、不同的批量或 CUDA Graph 都可能改变分界。

## 4. 测量口径

- 使用 Intel Core Ultra 9 275HX、RTX 5070 Laptop GPU、约 64 GB 内存，PyTorch 2.9.1+cu130。每次仅运行一个测速任务，PyTorch 内部和算子间线程数都设为 1。所有模式均打开 `use_speed`。CPU 模式的优化包括可用的推理缓存、GAE 递推及 Adam 加速，混合模式只有采样侧使用 CPU 优化。
- 每个环境、网络和设备组合先用单独实例预热 256 步和 1 个小批。随后用种子 0、1、2 分别从新初始化的网络做一次完整迭代，每个种子轮换三种模式的执行顺序。第一次 Adam 状态分配计入耗时。每次迭代更新 6 轮，每个小批 256 条，共 48 个梯度步。
- 计时从开始采样到更新结束，含真实的 reset、step、组批、批末估值、GAE、反向传播、参数更新与设备同步。更新前后显式等待 CUDA 完成。建环境、建模、预热、写盘、在线评估、固定 30 回合复评均不计。训练后期回合长度和模型状态都会改变，因此这些时间不能直接当作完整训练的用时，不能推导回报高低。
- 每种模式按三次总秒数取中位数。节省比例为 `1 − 混合秒数 / 参照秒数`，加速倍数为 `参照秒数 / 混合秒数`。胜次按相同种子逐一比较。三次足以找出大差距，小差异仍需复测。
- 每次记录首批缓冲区动作字节的 SHA-256 前 16 位，汇总时核对 CPU 和混合模式的动作摘要，主表 117 对全部一致。GPU 的随机数流不同，使用同一个种子也可能经历不同的轨迹。不同设备处理的是相同步数，不能假设三者使用逐项相同的样本。
- `rss_end_mib` 是进程在该次结束时的驻留内存，含之前的缓存。`gpu_peak_mib` 是重置峰值后 PyTorch 记录的显存峰值，不含驱动及其他程序。进程已初始化 CUDA，CPU 行也可能显示少量占用。`system_cpu_pct` 是全机占用。`cpu_mhz` 在本机读到固定的 2,700 MHz，无法反映实时睿频，未锁频。
- 首轮前十组的全机 CPU 占用中位数为 34.4%，最高为 100%。因此完整重跑了五个环境的 MLP 和 TCN，90 次复测的中位数为 10.6%，最高为 23.7%。主表统一采用这十组复测，其余使用原始测量。例子是 Humanoid MLP，首轮看起来混合节约 4.3%，复测却多花 5.0%。首轮保留在 `results/raw.csv`，复测在 `results/recheck/raw.csv`。

## 5. 正确性和适用范围

在混合模式下，普通 PPO、Trick 和 TCN 都做了离散与连续动作的短程对照。固定种子后开关 `use_speed`，首批动作和更新后参数逐项一致。采样副本只在更新和恢复后接收学习端参数，每组计时后也检查了两端参数是否相等。

断点对照覆盖了纯 GPU 的 CartPole、混合双环境的 CartPole、带 ObsRMS、RewardRMS 和 AdaptiveKL 的 Pendulum，以及带 TCN 的 LunarLander 和 Humanoid。固定同一设备模式，短程连续训练与中断恢复结果一致。没有比较跨设备长程收敛回报，也没有测多训练进程共用显卡时的吞吐量。

## 6. 复现

从 `PPO_reconstruct_file` 目录执行。下列命令写入新的 `logs/local`，保留随文数据。依赖当前训练环境、CUDA 版 PyTorch、psutil、Matplotlib 以及各环境依赖。单独复测可用 `--cases 1 2` 选取 [分项表](results/tables.md) 中的编号，完整绘图需有对应数据。

```powershell
$python = 'experience/benchmark/.venv/Scripts/python.exe'
$dir = 'experience/device_benchmark'
& $python -B "$dir/measure.py" --out "$dir/logs/local"
& $python -B "$dir/report.py" --folder "$dir/logs/local"
```

要重建本文图表，使用保存的全量数据和五环境复测数据。

```powershell
& $python -B "$dir/report.py" --folder "$dir/results" --repeat "$dir/results/recheck"
& $python -B -m unittest experience.device_benchmark.test_devices test_checkpoint.ResumeTests.test_device_resume experience.tcn_ppo.test_tcn.TCNTests.test_hybrid_resume
```

[measure.py](measure.py) 调用主 PPO 测 MLP，用 TCN 版 PPO 测时序分支和 Seaquest CNN。两种图像方案都输入灰度 4×84×84，CNN 使用三层卷积，MLP84 展平为 28,224 个特征。[report.py](report.py) 只读计时并出表绘图。[test_devices.py](test_devices.py) 检查设备选择、采样模型同步、训练入口、评估与各算法的短程更新。没有可用 CUDA 时，相关测试标记为跳过。

更新本文或 `results/summary.csv` 后，运行 `& $python -B "$dir/build_page.py"` 重新生成交互报告。生成时需要 Python 的 `Markdown` 包。生成后可直接打开 `index.html`，无需启动服务器。
