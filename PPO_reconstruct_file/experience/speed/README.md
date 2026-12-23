# 单环境 PPO 加速

[打开交互报告](index.html) · [实验目录](../../../index.html#experiments) · [逐次计时 CSV](timings.csv) · [设备选择](../device_benchmark/index.html)

在相同网络、采样量和更新预算下，打开 `use_speed` 后，CartPole、Pendulum 和 BipedalWalker 的一次采样与更新平均省时 **17.3%～28.9%**。三项任务各测 10 对，30 对中加速版都更快。这里测的是单环境 CPU 训练，不包含在线评估、写日志和模型保存。

## 1. 如何启用和检查

[主配置](../../config.py) 默认开启 `use_speed`。[普通 PPO](../../PPO2.py) 和 [Trick PPO](../trick/PPO2.py) 都调用 [PPOAcceleration](adaptive_ppo.py)。算法代码仍决定动作分布、优势和损失，加速组件负责在条件满足时减少重复计算。

在 `PPO_reconstruct_file` 下，用同一环境、种子和预算运行下面两条命令。两次都会实际训练并保存模型，适合核对训练流程。要复核分阶段耗时，请看第 3 节的计时范围。

```powershell
python experience/speed/adaptive_ppo.py --env Pendulum-v1 --seed 0 --iterations 10 --device-mode cpu --num-envs 1 --use-speed
python experience/speed/adaptive_ppo.py --env Pendulum-v1 --seed 0 --iterations 10 --device-mode cpu --num-envs 1 --baseline
```

两条命令都创建普通 PPO。开关打开和关闭时，输出分别在 `logs/speed/AdaptivePPO/` 和 `logs/speed/PPO/` 下的独立时间戳目录。`--baseline` 也可以写成 `--no-use-speed`。关闭它会保留算法、网络和训练预算。

| 设备模式 | 采样和评估推理 | 更新 | 打开加速后能用到什么 |
|---|---|---|---|
| `cpu` | CPU | CPU | 推理、动作、单环境组批及符合条件的 GAE 和 Adam 优化 |
| `hybrid` | CPU | GPU | CPU 采样和评估可用，GPU 更新保留原实现 |
| `cuda` | GPU | GPU | 此 CPU 加速组件停用，环境本身仍在 CPU 上执行 |

**怎样知道哪项生效？** 在一次完整采样结束后、同一进程内查看下列字段。这里的三个标志只描述推理阶段。GAE、Adam 和单掩码有各自的条件。

```python
print(agent.speed.enabled)
print(agent.speed.last_rollout_optimizations)
# 例如 {'backbone': True, 'env_action': True, 'sample': True}
```

## 2. 一次迭代能省下哪些计算

P4 每批与环境交互 2,048 次。每步都要决定一个动作，随后才会把整批样本交给学习端。先看每步重复的计算，再看每批的更新，容易找到最值得优化的部分。

### 采样和评估

| 优化 | 具体做法 | 适用条件与边界 |
|---|---|---|
| 推理上下文 | 在采样和评估期间使用 `torch.inference_mode()`，退出时恢复绑定 | CPU 且使用默认 FP32。训练反向传播走原网络 |
| MLP 主干 | 预先识别各层，用 `F.linear`、激活和可选的 LayerNorm 执行前向，直接引用现有权重 | 支持已知的 Sequential、Linear、NormedLinear 和 ReLU 或 Tanh。未知层、Dropout 或相关钩子使这项优化停用。CNN 编码器保留原实现 |
| 高斯标准差 | 对相同输出形状复用当前采样段内的标准差，更新后重新计算 | 适用于标准差仅由全局 `log_std` 决定的连续 Actor。如果改成状态相关标准差，要停用或重新设计这个缓存 |
| 动作采样 | 分类分布走归一化、softmax 和 multinomial，高斯分布调用 `torch.normal` | 仅接管参数和形状匹配的原生 Categorical 与 Normal。自定义分布沿用原采样方法。评估仍确定性选动作 |
| 环境动作 | 按动作空间复用整数转换、裁剪和缩放操作 | 标准离散动作或一维有限边界的 FP32 Box。自定义转换保留原方法。连续策略缓冲区仍保存变换前的样本 |

### 组批与更新

| 优化 | 具体做法 | 适用条件与边界 |
|---|---|---|
| 单掩码存储 | 单环境中仅保存并堆叠一次边界掩码，供 GAE 的两个参数共用 | 采样端先补时间截断价值，并传入同一掩码对象。向量环境另用二维张量 |
| GAE 逆序递推 | 克隆待累加项后，使用与 CPU 张量共享内存的 NumPy 视图，减少逐步调用 PyTorch 的开销 | FP32 的一维或二维输入，沿时间轴倒推，环境之间互不串联。其他情况使用张量递推 |
| 融合 Adam | 将符合条件的 CPU Adam 参数组设为 `fused=True`，恢复断点后重新检查 | 仅处理标准 Adam，需参数组支持 fused 且未启用 foreach。学习率、动量和梯度裁剪沿用训练代码 |

**为什么可以共用掩码？** 假设时间截断时奖励为 1，折扣为 0.99，重置前末状态的价值为 5。采样器把训练奖励写成 `1 + 0.99 × 5 = 5.95`，然后把两个掩码都置零。这样既不会再引用重置后的状态，也不会让下一回合的优势传回来。真实回报仍只计 1。若移除提前补值，就要重新区分终止与截断。

一个单独的存储对照说明了局部优化的限度。两个版本都开启其他加速，仅将双掩码换为单掩码。2,048 条样本写入和组批的平均耗时从 **2.693 ms 降至 2.133 ms**，共测 200 对。Walker 整轮却从 702.10 ms 变为 705.21 ms，10 对里各快 5 次。单独省去一列掩码，不能据此推断整轮有稳定加速或进程内存减半。

## 3. 单环境配对测速

2026 年 12 月 23 日，Intel Core Ultra 9 275HX，PyTorch 2.9.1，单进程、单环境，绑定逻辑 CPU 2，PyTorch 计算线程和互操作线程均为 1。普通 P4 的 Actor 和 Critic 都用两层 128 单元 ReLU。每批 2,048 步，6 轮，每小批 256 条，共 48 次优化器更新。

**每次迭代耗时，单位为毫秒。** 每个环境先用种子 83 分别预热两个版本。训练种子 0～4 各从相同初始化开始测两对，先关后开、先开后关各一对。每个种子先对两次计时取平均，再汇总五个种子的均值和样本标准差。省时比例按两组均值计算。

| 环境 | 关闭加速 | 开启加速 | 省时 | 开启更快 |
|---|---:|---:|---:|---:|
| CartPole-v1 | 903.90 ± 22.84 | 650.64 ± 68.51 | 28.0% | 10 / 10 |
| Pendulum-v1 | 879.34 ± 60.49 | 625.04 ± 47.16 | 28.9% | 10 / 10 |
| BipedalWalker-v3 | 1394.84 ± 49.65 | 1153.00 ± 60.89 | 17.3% | 10 / 10 |

| 环境 | 采样关闭 → 开启（ms） | 更新关闭 → 开启（ms） |
|---|---:|---:|
| CartPole-v1 | 648.39 → 453.93 | 255.51 → 196.71 |
| Pendulum-v1 | 631.63 → 440.56 | 247.71 → 184.48 |
| BipedalWalker-v3 | 1141.98 → 971.74 | 252.86 → 181.26 |

采样从 `explore_env` 开始，包含环境交互、组批和批末估值。更新包含 `PPO_learn` 和清空缓冲区。每次都从新建模型测第一批，因此包含推理路径首次自检，排除创建环境和模型的用时。Walker 仅采样部分就花了约 1 秒，其中环境物理仿真仍需逐步执行。

[逐次计时 CSV](timings.csv) 每行是一对，`first` 表示先测哪个版本。测试期间有其他进程运行，整机 CPU 占用约 38%～70%。文件中的 RSS 是计时结束时的进程工作集，不能当作峰值。未锁定 CPU 频率，绝对耗时会随机器和负载变化。以上数字只代表这次首批短测。

## 4. 如何验证结果一致

- **运行时自检。** 首次选择主干、采样器和动作转换时分别与原路径对照。测试在独立随机数上下文内执行，不调用真实环境的 `step()`。不支持的路径跳过加速，自检失败时该项回退并发出警告。
- **本次配对检查。** 30 对均逐项核对了采样批中的状态、动作、学习奖励、掩码、批末估值、更新后的模型参数、Adam 状态和 PyTorch CPU 随机数状态，结果相同。这里只验证首批，不能保证长程训练或跨设备逐位一致。
- **修改算法时。** 改 MLP 后检查 `backbone`，改概率分布后核对抽样结果、随机数消耗和 `log_prob`，改动作范围后检查环境实际收到的动作。修改截断处理时同时检查两个掩码。新结构可先关闭 `use_speed` 建立对照。

在 `PPO_reconstruct_file` 目录运行 [共享加速回归测试](../../test_ppo_speed.py)，覆盖离散与连续采样、分布切换、GAE、动作边界、异常清理和向量环境等路径。

```powershell
python -m unittest test_ppo_speed
```

[普通 PPO](../../PPO2.py) · [Trick PPO](../trick/PPO2.py) · [共享加速组件](adaptive_ppo.py) · [设备模式对照](../device_benchmark/index.html) · [Walker 控制变量实验](../walker/index.html)

更新网页时，安装 Python-Markdown 后从仓库根目录运行 `python PPO_reconstruct_file/experience/build_reports.py`。脚本读取两个专题的 README 和 CSV，只重新生成网页。
