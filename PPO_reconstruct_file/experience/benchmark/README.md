# 四个环境的 P4 基线

在本目录运行 `.\.venv\Scripts\python.exe train_benchmark.py`。默认用 **单环境 PPO，开启 CPU 加速**，同时训练 3 个独立策略，四个任务各训练种子 0、1、2。每次更新合计采样 2,048 步，总预算向上取整到完整批次。采样环境数和加速开关见主 [config.py](../../config.py) 的 `PPO_COBFIG['num_envs']` 和 `PPO_COBFIG['use_speed']`。本目录的默认并发数 `BENCHMARK_WORKERS = 3`、环境预算、训练种子和图像尺寸见 [benchmark_config.py](benchmark_config.py)。命令行 `--workers` 只覆盖本批次的并发数。

设备按主配置的 `device_mode` 选择，单次运行可加 `--device-mode cpu`、`--device-mode cuda` 或 `--device-mode hybrid`。混合模式在 CPU 采样和评估，整批转到 GPU 更新。多进程会各自占用显存，可从 `--workers 1` 开始。参见[单环境实测](../device_benchmark/README.md)。

## 选择训练方式

| 采样方式 | PPO 关闭加速 | PPO 开启加速 |
|---|---|---|
| 1 个环境采 2,048 步 | `--baseline` | 默认，可显式加 `--use-speed` |
| 8 个环境各采 256 步 | `--num-envs 8 --baseline` | `--num-envs 8` |

在本目录做两次更新的短测，以下两条命令可比较同一个训练种子、同样 8 个采样环境下开关加速的结果。

```powershell
.\.venv\Scripts\python.exe -B train_benchmark.py --env MiniGrid-DistShift1-v0 --seed 0 --iterations 2 --workers 1 --num-envs 8
.\.venv\Scripts\python.exe -B train_benchmark.py --env MiniGrid-DistShift1-v0 --seed 0 --iterations 2 --workers 1 --num-envs 8 --baseline
```

- `--workers` 决定同时训练几个独立策略，每个训练进程使用 1 条 PyTorch 计算线程。`--num-envs` 决定每个策略的采样环境数，须整除 2,048。单环境直接在训练进程采样。向量模式每个采样环境占一个子进程，训练进程批量计算动作。例如 `--workers 3 --num-envs 8` 最多同时训练 3 个策略，另有 24 个采样子进程。
- 第 i 个环境首次用 `seed + 10000 × i` 初始化，i 从 0 开始。之后每个环境独立推进。训练种子 0 对应 0、10000、…、70000。在线评估始终在独立单环境中进行，首次使用训练种子。固定 30 回合复评规则不变。
- `use_speed` 只选择执行实现。`--baseline` 与 `--no-use-speed` 等价。检查加速前后是否一致，要固定训练种子和环境数。改变环境数会改变采样轨迹和 GAE 的分段位置，即使总步数相同，训练曲线也可能不同。

## 环境与训练预算

| 环境 | 输入 | 每种子更新次数 | 每种子训练动作步 |
|---|---|---:|---:|
| Humanoid-v5 | 原始 348 维观测 | 2,442 | 5,001,216 |
| MiniGrid-MultiRoom-N6-v0 | 局部 7×7 网格的物体、颜色和状态独热编码，拼接朝向独热向量；任务文字固定 | 1,465 | 3,000,320 |
| MiniGrid-DistShift1-v0 | 与 MultiRoom 共用局部网格和朝向编码，只在第一张地图采样和更新 | 245 | 501,760 |
| ALE/Seaquest-v5 | 首批灰度图为 42×42，分辨率对照为 84×84。两组均除以 255，最近 4 帧展平给 MLP | 2,442 | 5,001,216 |

单独复现 84×84 对照可运行 `.\.venv\Scripts\python.exe train_benchmark.py --env ALE/Seaquest-v5 --workers 3`。尺寸取自 [benchmark_config.py](benchmark_config.py) 的 `SEAQUEST_FRAME_SIZE`，随模型配置保存。固定种子复评读取各模型训练时的尺寸，首批旧模型使用 42×42。

四个任务共用 [PPO2.py](../../PPO2.py) 的训练实现，P4 超参数取自主目录的 [config.py](../../config.py)。Actor 和 Critic 各用两层 128 单元 MLP。PPO 更新 6 轮，小批 256，固定学习率 0.0003，熵系数 0。环境保留原生奖励和终止规则。Seaquest 使用 v5 默认跳帧和黏性动作，预算按提交动作的次数计算。训练、在线评估和固定种子复评均用本目录的 `benchmark_envs.py` 创建环境。

## 核对运行和结果

每批的 `logs/batch_P4_*/batch.log` 记录调度，`jobs/` 保存单组日志。批次名中的 `AdaptivePPO_n8` 沿用历史命名，表示开启加速和 8 个采样环境。开关加速均使用 [PPO2.PPO](../../PPO2.py)，与 Trick 版共用 [PPOAcceleration](../speed/adaptive_ppo.py)。每个运行的 `config.json` 记录 `agent_class`、`use_speed`、`num_envs` 和 `env_seeds`。加速版在日志末尾打印最后一批实际启用的网络主干、动作转换和动作采样优化。

完成后，`ppo_summary.csv` 的每一行对应一个环境的一项指标。每个训练种子占一列，最后三列是跨训练种子的均值、样本标准差和样本方差。三个回报口径如下。

| CSV 指标 | 每个训练种子如何得到一个读数 |
|---|---|
| `last_update_return` | 第 N 次更新刚结束，最终策略在在线评估环境走 1 回合的原始回报 |
| `last_50_mean` | 第 N−49 至 N 次更新后各测 1 回合，取这 50 个回报的均值。短测不足 50 次时留空 |
| `fixed_seed_mean` | 加载第 N 次更新的最终权重，在 91000–91029 各测 1 回合，取 30 个回报的均值 |

`learning_curves.png` 显示每个种子的 50 次滑动平均，再跨种子画均值及一个样本标准差的阴影。

单独运行 DistShift 可用 `.\.venv\Scripts\python.exe train_benchmark.py --env MiniGrid-DistShift1-v0 --workers 3`。三项常规读数都在 DistShift1 上测量。训练结束后，用同一份最终权重在 DistShift2 上测相同的 30 个种子，`extra_eval.json` 保留各回合回报。CSV 另列两张地图各自的成功率和第二张地图的平均回报。回报大于零表示到达目标。默认的两张地图各自有固定起点、朝向和岩浆位置，30 个重置种子会重复该布局。跨布局表现要看 DistShift1 与 DistShift2 的差异。

本机 `.venv` 使用 myofrl 的 Python 3.11 和共享的 PyTorch、Gymnasium 1.1.1、ALE 0.11.2、OpenCV，并在目录内安装 MuJoCo 3.3.7、MiniGrid 3.0.0 和 imageio 2.38.2。

批量调度、固定种子复评、指标统计和画图均复用主目录的实现。benchmark 入口传入环境创建函数，训练和复评按同一份模型配置构造观测。本目录的 ppo_report.py 为已启动的旧进程和历史模型保留复评入口。
