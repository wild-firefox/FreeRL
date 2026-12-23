# 普通 PPO 的 P4 基线

从仓库根目录运行以下命令，在 CartPole-v1 和 Pendulum-v1 各训练种子 0～4。默认两个 CPU 训练进程，每个进程运行一个开启加速的单环境 PPO。每组的预算由 config.py 的 TRAIN_ITERATIONS 指定，当前 CartPole 更新 100 次，Pendulum 更新 200 次，每次 2,048 个环境步。追加 `--env Pendulum-v1` 可单独运行 Pendulum。

```powershell
python PPO_reconstruct_file/train_p4.py --workers 2
```

普通 PPO 使用固定学习率 0.0003、零熵奖励、6 个 epoch、小批 256、γ=0.99、GAE λ=0.95。连续策略采用线性均值，训练时在 buffer 保存高斯原始样本，执行时先取 tanh 再映射到环境动作范围，评估时执行 tanh(均值)。CartPole 使用分类分布采样，评估取 logits 最大的动作。Walker 的原始消融和参数对照见 [实验 README](experience/walker/README.md)。

普通离散和连续环境的单环境 Memory 保留 `state, action, reward, mask_1, mask_2`。其中 `mask_1` 控制 TD 的下一状态估值，`mask_2` 控制 GAE 是否跨步递推。纯时间截断时已经把重置前的末状态价值补进学习奖励，因此本采样器的两个掩码都等于 `1 - done`。开启 CPU 加速时，[SingleMaskMemory](experience/speed/adaptive_ppo.py) 每步只存 `state, action, reward, mask`，组批后 `masks_1` 和 `masks_2` 指向同一份只读张量。若自行实现未提前补偿截断价值的采样器，请保留两个独立的掩码。GAE 接口仍支持分别传入两个掩码。

主版、Trick 和多成员 PPO 在第一轮梯度更新前，用整批观测和原始动作算一次旧策略的联合对数概率，后续各轮共用这个固定分母。采样和重算要用相同的参数、实际网络输入和确定的前向过程。P4 关闭 Dropout，开启 ObsRMS 时直接使用当时已归一化的观测。单步和批量计算可能有 FP32 舍入差异。

[斗地主](experience/game/botzone_FightTheLandlord/train.py) 每手的合法候选不同，保留有序候选及所选动作的 `old_log_probs`。[Trick PPO](experience/trick/PPO2.py) 收到该字段就直接用作分母，仍用当时的候选计算新概率。需要完整 KL 时另取旧分布。多成员 F 组在任何成员更新前冻结来源和接收方的分布，G 组单独计算混合策略的概率。

## 运行配置

[config.py](config.py) 统一设置普通 PPO 的默认运行方式。命令行参数只覆盖本次运行。

| 配置 | 默认值 | 作用 | 命令行 |
|---|---:|---|---|
| `PPO_COBFIG['num_envs']` | 1 | 同一个策略控制多少个采样环境，须整除 `PPO.horizon` | `--num-envs 8` |
| `PPO_COBFIG['device_mode']` | `cpu` | 选择采样、评估与更新设备 | `--device-mode cpu`、`cuda` 或 `hybrid` |
| `PPO_COBFIG['use_speed']` | True | 启用普通 PPO 和 Trick PPO 共用的 CPU 加速 | `--use-speed`、`--baseline` 或 `--no-use-speed` |
| `TRAIN_WORKERS` | 2 | 主目录批量训练时同时运行的独立策略数 | `--workers 2` |
| [`BENCHMARK_WORKERS`](experience/benchmark/benchmark_config.py) | 3 | benchmark 独立设置的并发任务数 | `--workers 3` |
| `PPO_COBFIG['cpu_threads']` | 1 | 每个 CPU 训练进程的 PyTorch 计算线程数 | 在配置中修改 |

`PPO2.py`、`experience/speed/adaptive_ppo.py`、`train_p4.py` 和 [benchmark](experience/benchmark/README.md) 共用这些开关。`train_ppo_trpo.py` 和 `train_trgppo.py` 中只有普通 PPO 和 PPO_lr_decay 读取加速与向量采样选项。向量采样使用迭代预算，在这两个混合训练入口需要加 `--by-iteration`。TRPO、TRGPPO 继续单环境训练。历史 Walker 与 trick 消融使用各自的实现和采样设置，trick 的实际环境数看 `tricks.num_envs`，缺省为 1。

直接运行 [PPO2.py](PPO2.py) 时，文件末尾依次复制主配置、创建训练环境、构造 `PPO(config)` 并调用 `train`。普通版和 [Trick 版](experience/trick/PPO2.py) 各自持有一个 `PPOAcceleration` 实例，两版都用 `config['use_speed']` 选择是否加速。两种模式保存的 `agent_class` 都是 `PPO`，实际开关、环境数和种子见 `config.json` 的 `use_speed`、`num_envs` 和 `env_seeds`。具体启用的采样优化项见训练日志。

[train_tricks.py](experience/trick/train_tricks.py) 也接受 `--use-speed` 和 `--baseline`。关闭加速仍按原方案做归一化、探索计数、KL 调节和 CNN 编码。Trick 的采样环境数由实验方案决定。历史配置缺少 `use_speed` 时默认关闭加速。

## 中断后从哪一步继续

普通 PPO、benchmark 和 Trick PPO 共用 [config.py](config.py) 的 `PPO_COBFIG['checkpoint']`。默认 `enabled=True`、`interval=50`、`resume_path=None`。第 1 次更新、每满 50 次更新和达到目标迭代数时，先把完整断点写到临时文件，再替换同一份 `model_latest.pth`。例如第 127 次更新中断，重启后会从已保存的第 100 次接着做第 101 次。将 `interval` 改成 1 可在每次更新后保存，磁盘写入量也会增加。按回合训练只在完整更新后保存，最后不足一批的采样需从上个断点重做。

从仓库根目录执行。将路径替换成训练目录中的文件，保留同目录的 `config.json`、TensorBoard 事件和 `model_best.pth`。仅加载自己信任的断点。

```powershell
# 普通 PPO 和 Trick PPO 均可用。沿用原计划，续写原目录
python PPO_reconstruct_file/train_batch.py --resume "训练目录/model_latest.pth"
# 或将累计目标改为 2,004 次，已有 334 次时再更新 1,670 次
python PPO_reconstruct_file/train_batch.py --resume "训练目录/model_latest.pth" --iterations 2004
```

也可在单次训练前设置 `config['checkpoint']['resume_path']`，其余参数保留原实验值。多种子批次应把这个全局路径留空，每个任务各存一份。上述命令只更新指定种子的训练目录，批次汇总需另行刷新。[多策略实验](experience/multi_ppo/README.md#中断恢复与追加预算)有自己的队列入口，A 组也走该入口。

| 文件 | 保存内容与用途 |
|---|---|
| `model_latest.pth` | 更新结束后的模型、Adam、各随机数状态、训练与在线评估环境、当前观测和回合进度。Trick 版还恢复归一化统计、探索计数和调节后的学习率。 |
| `model_best.pth`、`model_final.pth` | 评估最佳、最终策略。历史权重缺少的模拟器现场无法事后补出。 |

[env_checkpoint.py](env_checkpoint.py) 只处理环境现场，算法各自保存学习状态。CartPole、Pendulum、Humanoid 和 MiniGrid 恢复模拟器或网格状态，LunarLander 和 Seaquest 回放当前回合，Seaquest 同时恢复 ALE 和叠帧。Walker 的 Box2D 世界跨回合复用，需按顺序回放此前的重置和动作，恢复耗时会随步数增加。每 100 万个 Walker 动作约占 15.3 MiB，训练和在线评估分别记录。向量采样逐个恢复子环境。重放只执行已记录的动作，不更新模型或累计训练步数。

保持相同环境版本、封装和设备设置。LinearLR 的学习率依赖计划终点，只能按原预算恢复。新环境尚未实现恢复时可设 `enabled=False`，仍保存最佳和最终权重。可在本目录运行 `python -m unittest test_checkpoint` 做短程对照。

## 设备模式

| `device_mode` | 策略采样与评估 | GAE、前后向与 Adam |
|---|---|---|
| `cpu` | CPU | CPU |
| `cuda` | GPU | GPU |
| `hybrid` | CPU | GPU |

Gymnasium 的环境步进仍在 CPU。选择后两项需要可用 CUDA。单环境示例可从仓库根目录运行。

```powershell
python PPO_reconstruct_file/PPO2.py --env Pendulum-v1 --iterations 3 --device-mode hybrid
```

[公共设备函数](PPO2_utils.py)按采样端和学习端返回两个设备。普通 PPO、Trick 和 TCN 的混合模式在采样端整批计算旧动作对数概率，将轨迹、末值、归一化统计传给学习端，完成更新后把参数同步回采样模型。优化器只在学习端维护。Dropout 需为 0。使用外部脚本直接加载 `agent.P` 后，请在采样前调用 `sync_rollout_model(agent)`。内置权重加载和固定种子评估已经处理同步。

`use_speed` 独立控制 CPU 优化。混合模式可以加速 CPU 推理，GPU 更新使用原 PyTorch 路径。续训沿用原设备模式，旧配置的 `use_gpu=False/True` 对应 `cpu/cuda`。跨设备的浮点运算与随机数流可能不同。参见[各环境与网络规模的测速](experience/device_benchmark/README.md)。

## CPU 加速和向量采样

从仓库根目录运行 [adaptive_ppo.py](experience/speed/adaptive_ppo.py)。默认开启加速，加 `--baseline` 关闭。两者读取相同的 [config.py](config.py)，结果沿用原目录名，分别写入 `PPO_reconstruct_file/logs/speed/AdaptivePPO/` 和 `PPO_reconstruct_file/logs/speed/PPO/`。省略 `--iterations` 时使用该环境的默认预算。原先直接调用 `AdaptivePPO(cfg)` 的脚本改为从对应的 `PPO2.py` 导入 `PPO`，并调用 `PPO(dict(cfg, use_speed=True))`。

```powershell
python -B PPO_reconstruct_file/PPO2.py --env CartPole-v1 --iterations 2 --num-envs 8
python -B PPO_reconstruct_file/experience/speed/adaptive_ppo.py --env Pendulum-v1 --seed 0 --iterations 10
python -B PPO_reconstruct_file/experience/speed/adaptive_ppo.py --env Pendulum-v1 --seed 0 --iterations 10 --baseline
python -B PPO_reconstruct_file/test_ppo_speed.py
```

加 `--num-envs 8` 后，一个策略控制 8 个环境，每个环境采 256 步。第 i 个环境首次使用 `seed + i × VEC_SEED_STRIDE`，i 从 0 开始，默认间隔为 10,000。改变环境数会改变采样轨迹和 GAE 分段。比较加速开关的效果时应固定环境数和训练种子。历史加速实验和旧实现保存在本机 `experience/speed/archive/`，不参与导入。

改普通 PPO 的采样和更新时编辑 [PPO2.py](PPO2.py)，改消融实验时编辑 [experience/trick/PPO2.py](experience/trick/PPO2.py)。两版分别保留自己的 `explore_env`、`GAE`、`PPO_learn` 和 `evaluate`。共用的加速组件只处理推理、折扣和递推以及 Adam 执行选项。单环境 GAE 使用 `[T]`，向量环境使用 `[T, N]`，每列沿时间独立倒推，算完才展平优势与回报。开启加速时，CPU 上这两种形状的 float32 张量通过 NumPy 视图递推，其他情况用同一循环处理张量。动作范围和环境交互见 [PPO2_utils.py](PPO2_utils.py)。

换动作分布时修改 `PolicyModel.distribution_spec` 返回的分布类和构造参数。例如连续分支可用 `return torch.distributions.Laplace, {'loc': mean, 'scale': std}`。采样、评估和更新都读取这份定义。仅在实际类型和参数形式匹配原生 `Normal(loc, scale)` 或 `Categorical(logits)` 时尝试快速抽样。其他分布、子类和参数形式自动走原分布的 `sample()`。新旧策略通过 `action_log_prob` 保留批次轴，只对动作维度求和。若新分布的支持集、确定性动作或熵定义变化，还要检查动作变换、评估规则与熵奖励是否适用。

加速文件只负责执行方式。首次启用时分别检查网络主干、采样随机状态和环境动作转换，某一项不适用时只关闭该项。原始 Actor 前向和环境包装器仍会执行。CPU 推理按实际采样批次形状校验，单环境评估与向量采样分别缓存动作转换。按批缓存标准差依赖 P4 的状态无关 `log_std`。增加新 Trick 或换 PyTorch 版本后，建议固定环境数做同种子回归测试。

## 结果读法

训练与在线评估分别创建环境。单环境训练（向量训练时为第 0 个环境）和独立在线评估首次各调用一次 `reset(seed=s)`，后续各自用 `reset()` 推进。每次更新后确定性评估一回合。在线曲线用于观察学习趋势，比较最终策略以相同的 30 个初始种子复评为主。单个种子的运行目录会生成 ppo_metrics.json（含在线曲线与 30 个单回合原值）和 learning_curves.png。

| ppo_summary.csv 的指标 | 完成 N 次更新时的含义 |
|---|---|
| last_update_return | 第 N 次更新后当场评估的单回合回报 |
| last_50_mean | 最后 50 次更新后各测一回合，取 50 个回报的平均值 |
| fixed_seed_mean | 从第 N 次更新后的 model_final.pth 加载最终 Actor，逐回合传入固定种子 91000～91029，取 30 回合平均值 |

批次目录 logs/batch_P4_* 下的 ppo_summary.csv 按环境列出每个训练种子的三个读数，再按训练种子计算均值、样本标准差和样本方差（分母为种子数减一）。同目录的 learning_curves.png 按环境分面，每个面板画一条均值线。每个种子先取最近至多 50 次更新的平均回报，例如第 10 个点使用第 1～10 次，第 51 个点使用第 2～51 次。然后逐点取五个种子的均值，阴影为均值 ±1 个跨种子样本标准差。图中分钟数取每个运行从第 0 次到末次在线评估的时间差，再对训练种子取平均。
