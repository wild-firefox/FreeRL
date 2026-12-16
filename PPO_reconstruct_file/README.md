# 普通 PPO 的 P4 基线

从仓库根目录运行以下命令，在 CartPole-v1 和 Pendulum-v1 各训练种子 0～4。默认两个 CPU 训练进程，每个进程运行一个开启加速的单环境 PPO。每组的预算由 config.py 的 TRAIN_ITERATIONS 指定，当前 CartPole 更新 100 次，Pendulum 更新 200 次，每次 2,048 个环境步。追加 `--env Pendulum-v1` 可单独运行 Pendulum。

```powershell
python PPO_reconstruct_file/train_p4.py --workers 2
```

普通 PPO 使用固定学习率 0.0003、零熵奖励、6 个 epoch、小批 256、γ=0.99、GAE λ=0.95。连续策略采用线性均值，训练时在 buffer 保存高斯原始样本，执行时先取 tanh 再映射到环境动作范围，评估时执行 tanh(均值)。CartPole 使用分类分布采样，评估取 logits 最大的动作。Walker 的原始消融和参数对照见 [实验 README](experience/walker/README.md)。

## 运行配置

[config.py](config.py) 统一设置普通 PPO 的默认运行方式。命令行参数只覆盖本次运行。

| 配置 | 默认值 | 作用 | 命令行 |
|---|---:|---|---|
| `PPO_COBFIG['num_envs']` | 1 | 同一个策略控制多少个采样环境，须整除 `PPO.horizon` | `--num-envs 8` |
| `PPO_COBFIG['use_speed']` | True | 启用普通 PPO 和 Trick PPO 共用的 CPU 加速 | `--use-speed`、`--baseline` 或 `--no-use-speed` |
| `TRAIN_WORKERS` | 2 | 主目录批量训练时同时运行的独立策略数 | `--workers 2` |
| [`BENCHMARK_WORKERS`](experience/benchmark/benchmark_config.py) | 3 | benchmark 独立设置的并发任务数 | `--workers 3` |
| `PPO_COBFIG['cpu_threads']` | 1 | 每个 CPU 训练进程的 PyTorch 计算线程数 | 在配置中修改 |

`PPO2.py`、`experience/speed/adaptive_ppo.py`、`train_p4.py` 和 [benchmark](experience/benchmark/README.md) 共用这些开关。`train_ppo_trpo.py` 和 `train_trgppo.py` 中只有普通 PPO 和 PPO_lr_decay 读取加速与向量采样选项。向量采样使用迭代预算，在这两个混合训练入口需要加 `--by-iteration`。TRPO、TRGPPO 继续单环境训练。历史 Walker 与 trick 消融使用各自的实现和采样设置，trick 的实际环境数看 `tricks.num_envs`，缺省为 1。

直接运行 [PPO2.py](PPO2.py) 时，文件末尾依次复制主配置、创建训练环境、构造 `PPO(config)` 并调用 `train`。普通版和 [Trick 版](experience/trick/PPO2.py) 各自持有一个 `PPOAcceleration` 实例，两版都用 `config['use_speed']` 选择是否加速。两种模式保存的 `agent_class` 都是 `PPO`，实际开关、环境数和种子见 `config.json` 的 `use_speed`、`num_envs` 和 `env_seeds`。具体启用的采样优化项见训练日志。

[train_tricks.py](experience/trick/train_tricks.py) 也接受 `--use-speed` 和 `--baseline`。关闭加速仍按原方案做归一化、探索计数、KL 调节和 CNN 编码。Trick 的采样环境数由实验方案决定。历史配置缺少 `use_speed` 时默认关闭加速。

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
