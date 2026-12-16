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

[打开离线交互实验台](index.html#explore)　·　主表含 72 个任务与配置组合，去重后 306 / 306 份训练记录完成复评，累计 293.6 个进程小时。主表快照 2026-12-16 16:47（香港时间）。

<a id="sec01"></a>

## 01　从观测、动作和奖励认识任务

考虑两个都拿到零分的策略。一个在六个房间里从未抵达出口，另一个在旧地图能走通、换了布局就掉进岩浆。前者先看能否探索到奖励，后者要分开测训练分布和未见地图。单一总难度不能告诉我们该调哪个参数。

### 环境总表

先看智能体能观察什么、能控制什么，再看得分如何产生、轨迹如何结束。下表收录 40 项环境或实验协议。可先比较连续控制的两个 Humanoid，再看 MiniGrid 和 Atari 的奖励。**表中的动作是送入环境的动作。** 原始环境观测与输入网络的特征有时不同，尤其是图像和网格。

| 任务与出处 | 任务族 | 难度 | 奖励 rₜ | 奖励密度 | 观测空间及范围 | 动作空间及范围 | 任务结构与决策时钟 | 终止与截断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/classic_control/cartpole.py) | 经典控制 | 2.0 | 1，含终止步 | 密集 | 4 维。车位 ±4.8、杆角 ±0.419，速度无界 | 离散 2，左或右 | 回合 · 定步 | 车位越 ±2.4 或杆角越 ±12° 终止，500 步截断 |
| [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/classic_control/pendulum.py) | 经典控制 | 3.0 | −(θ² + 0.1ω² + 0.001a²)，θ 归入 [−π,π) | 密集 | 3 维。cos θ、sin θ 为 ±1，角速度 ±8 | 力矩 ∈ [−2,2] | 持续 · 定步 | 200 步截断 |
| [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/box2d/lunar_lander.py#L555-L605) | Box2D | 4.5 | ΔΦ − 0.30m − 0.03s<br>静止着陆改为 +100，撞毁或飞出改为 −100 | 塑形 + 终局 | 8 维。位置 ±2.5，速度与角速度 ±10，角度 ±2π，两脚接触 0/1 | 离散 4，关、左、主、右 | 回合 · 定步 | 撞毁、飞出横界或着陆静止终止，1,000 步截断 |
| [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/box2d/bipedal_walker.py#L549-L572) | Box2D | 6.0 | Δ(130x/30 − 5∣θ∣) − 0.028∥a∥₁<br>摔倒或退界改为 −100 | 密集 + 失败 | 24 维。角度约 ±π，速度 ±5，接触 0/1，测距实际 [0,1] | [−1,1]⁴ | 回合 · 定步 | 摔倒、退到起点左侧或到终点终止，1,600 步截断 |
| [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/swimmer_v5.py) | MuJoCo | 3.0 | vₓ − 10⁻⁴∥a∥² | 密集 | ℝ⁸ | [−1,1]² | 持续 · 定步 | 1,000 步截断 |
| [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/half_cheetah_v5.py) | MuJoCo | 4.0 | vₓ − 0.1∥a∥² | 密集 | ℝ¹⁷ | [−1,1]⁶ | 持续 · 定步 | 1,000 步截断 |
| [Hopper-v5](https://gymnasium.farama.org/environments/mujoco/hopper/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/hopper_v5.py) | MuJoCo | 4.5 | vₓ + H − 0.001∥a∥² | 密集 | ℝ¹¹ | [−1,1]³ | 回合 · 定步 | 跳跃高度、躯干角或状态异常终止，1,000 步截断 |
| [Walker2d-v5](https://gymnasium.farama.org/environments/mujoco/walker2d/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/walker2d_v5.py) | MuJoCo | 5.5 | vₓ + H − 0.001∥a∥² | 密集 | ℝ¹⁷ | [−1,1]⁶ | 回合 · 定步 | 高度超出 (0.8,2) 或倾角超出 (−1,1) 终止，1,000 步截断 |
| [Ant-v5](https://gymnasium.farama.org/environments/mujoco/ant/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/ant_v5.py) | MuJoCo | 6.0 | vₓ + H − 0.5∥a∥² − 0.0005∥clip(F,−1,1)∥² | 密集 | ℝ¹⁰⁵，含外力 | [−1,1]⁸ | 回合 · 定步 | 高度超出 [0.2,1] 或状态非有限时终止，1,000 步截断 |
| [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v5.py) | MuJoCo | 7.5 | 1.25vₓ + 5H − 0.1∥a∥² − min(5×10⁻⁷∥F∥²,10) | 密集 | ℝ³⁴⁸，含惯量、力和速度 | [−0.4,0.4]¹⁷ | 回合 · 定步 | 躯干高度不在 (1,2) 时终止，1,000 步截断 |
| [Humanoid-DR (自定义)](https://proceedings.mlr.press/v157/zhao21b/zhao21b.pdf) · [细节](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v5.py) | MuJoCo | 9.0 | 建议式　r = r<sub>Humanoid-v5</sub>，改变质量、摩擦及重力 | 密集 | ℝ³⁴⁸，隐藏随机化参数 | [−0.4,0.4]¹⁷ | 回合 · 定步，按局换动力学 | 沿用 v5 的高度终止，1,000 步截断 |
| [MiniGrid-MultiRoom-N2-S4-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) · [细节](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/envs/multiroom.py) | MiniGrid | 3.5 | I(到目标) × (1 − 0.9t/40) | 稀疏 | 7×7×3 编码 ∈ [0,255]，方向 0–3，任务文本 | 离散 7，编号 0–6 | 回合 · 定步 | 到目标终止，40 步截断 |
| [MiniGrid-MultiRoom-N4-S5-v1](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) · [细节](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/__init__.py#L355-L366) | MiniGrid | 6.0 | I(到目标) × (1 − 0.9t/80) | 稀疏 | 7×7×3 编码 ∈ [0,255]，方向 0–3，任务文本 | 离散 7，编号 0–6 | 回合 · 定步 | 到目标终止，80 步截断 |
| [MiniGrid-MultiRoom-N6-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) · [细节](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/envs/multiroom.py) | MiniGrid | 7.0 | I(到目标) × (1 − 0.9t/120) | 稀疏 | 7×7×3 编码 ∈ [0,255]，方向 0–3，任务文本 | 离散 7，编号 0–6 | 回合 · 定步 | 到目标终止，120 步截断 |
| [MiniGrid-DistShift1 → 2-v0](https://minigrid.farama.org/environments/minigrid/DistShiftEnv/) · [细节](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/envs/distshift.py) | MiniGrid | 6.0 | I(到目标) × (1 − 0.9t/252) | 稀疏 | 7×7×3 编码 ∈ [0,255]，方向 0–3，任务文本 | 离散 7，编号 0–6 | 回合 · 定步 | 到目标或岩浆终止，252 步截断 |
| [HandManipulateBlockDense-v1](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block/) | Robotics | 7.5 | −10∥p − p<sub>目标</sub>∥ − θ，θ 为朝向误差 | 密集 | 手部与物体状态 ℝ⁶¹，当前和目标位姿各 ℝ⁷ | [−1,1]²⁰ | 持续 · 定步 | 成功后继续，50 步截断 |
| [ALE/Pong-v5](https://ale.farama.org/environments/pong/) | ALE | 3.5 | Δ分数，赢球 +1，输球 −1 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 6 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/Breakout-v5](https://ale.farama.org/environments/breakout/) | ALE | 4.5 | Δ分数，击砖计分 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 4 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/SpaceInvaders-v5](https://ale.farama.org/environments/space_invaders/) | ALE | 5.0 | Δ分数，击中目标计分 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 6 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/BeamRider-v5](https://ale.farama.org/environments/beam_rider/) | ALE | 6.0 | Δ分数，清除目标计分 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 9 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/Alien-v5](https://ale.farama.org/environments/alien/) | ALE | 6.5 | Δ分数，清除虫卵等计分 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 18 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/Amidar-v5](https://ale.farama.org/environments/amidar/) | ALE | 7.0 | Δ分数，走格与围框计分 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 10 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ALE/Seaquest-v5](https://ale.farama.org/environments/seaquest/) | ALE | 8.0 | Δ分数，击敌、救人和剩余氧气结算 | 事件得分 | RGB 210×160×3，整数 [0,255] | 离散 18 | 回合 · 每次动作 4 帧 | 游戏结束终止，108,000 帧截断 |
| [ShadowHand](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/shadow_hand.py) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/ShadowHand.yaml) | Isaac Gym | 8.0 | −10d + 1/(θ+0.1) − 0.0002∥a∥² + 250I(θ≤0.1) | 密集 + 成功 | 完整状态 211 维，裁至 ±5 | [−1,1]²⁰ | 回合 · 定步 | 掉落重置，成功换目标，预算 600 步 |
| [AllegroHand](https://arxiv.org/html/2407.20230v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_hand.py) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/AllegroHand.yaml) | Isaac Gym | 7.5 | −10d + 1/(θ+0.1) − 0.0002∥a∥² + 250I(θ≤0.1) | 密集 + 成功 | 完整状态 88 维，裁至 ±5 | [−1,1]¹⁶ | 回合 · 定步 | 掉落重置，成功换目标，预算 600 步 |
| [AllegroKuka Regrasping](https://arxiv.org/html/2407.20230v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L761-L800) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/env/regrasping.yaml) | Isaac Gym | 9.0 | 结构式　R指尖 + R抬升 + R关键点 + B到位保持 − C动作 | 密集 + 成功 | 关节、物体和关键点，ℝⁿ。n 随传感器和关键点数变化 | [−1,1]²³ | 回合 · 定步 | 掉落或达重置条件，预算 300 步 |
| [AllegroKuka Reorientation](https://arxiv.org/html/2407.20230v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L761-L800) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/env/reorientation.yaml) | Isaac Gym | 9.5 | 结构式　R指尖 + R抬升 + R关键点 + B重定向 − C动作 | 密集 + 成功 | 关节、物体和关键点，ℝⁿ。n 随传感器和关键点数变化 | [−1,1]²³ | 回合 · 定步 | 掉落或达重置条件，预算 600 步 |
| [AllegroKuka Throw](https://arxiv.org/html/2407.20230v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L761-L800) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/env/throw.yaml) | Isaac Gym | 9.0 | 结构式　R指尖 + R抬升 + R关键点 + B入筐 − C动作 | 密集 + 成功 | 关节、物体和关键点，ℝⁿ。n 随传感器和关键点数变化 | [−1,1]²³ | 回合 · 定步 | 掉落或达重置条件，预算 300 步 |
| [Two-Arms Reorientation](https://arxiv.org/html/2603.01741v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_two_arms.py#L714-L759) | Isaac Gym | 10.0 | 结构式　R双手指尖 + R抬升 + R关键点 + B成功 | 密集 + 成功 | 双手与物体关键点，ℝⁿ。n 随关键点数变化 | [−1,1]⁴⁶ | 回合 · 定步 | 掉落、成功计数达上限或超时重置 |
| [FrankaCubePush](https://arxiv.org/html/2603.01741v1) | Isaac Gym | 6.5 | 建议式　w₁(d旧 − d新) + w₂I(到位) | 建议密集 | 机械臂、方块和目标位姿，界限未核实 | 连续，控制维数及界限未核实 | 回合 · 定步 | 到位判据和时限依任务配置 |
| [FrankaCubeStack](https://arxiv.org/html/2603.01741v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/franka_cube_stack.py#L632-L670) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/FrankaCubeStack.yaml) | Isaac Gym | 7.5 | 成功得 16，否则 0.1 max(D,A) + 1.5I(抬起) + 2A | 密集 + 成功 | 默认 OSC 为 19 维，裁至 ±5 | OSC 为 [−1,1]⁷ | 回合 · 定步 | 堆好且松手终止，预算 300 步 |
| [Isaac Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/humanoid.py) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/humanoid.py#L287-L334) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/Humanoid.yaml) | Isaac Gym | 7.0 | Δ推进势函数 + 2 + R直立 + R朝向 − 0.01∥a∥² − 0.05E − C关节<br>摔倒改为 −1 | 密集 + 失败 | ℝ¹⁰⁸，姿态、关节和接触等 | [−1,1]²¹ | 回合 · 定步 | 高度低于 0.8 时重置，预算 1,000 步 |
| [Anymal](https://arxiv.org/html/2603.01741v1) · [细节](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/anymal.py#L274-L310) · [配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/Anymal.yaml) | Isaac Gym | 6.0 | Δt max(0, Tᵥ + 0.5Tω − 0.000025∥τ∥²) | 密集 | 48 维，裁至 ±5 | [−1,1]¹² | 回合 · 定步 | 躯干或膝部异常接触重置，50 秒超时 |
| [ANYmal-C Rough](https://github.com/isaac-sim/IsaacLab/tree/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_c) · [细节](https://github.com/isaac-sim/IsaacLab/blob/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py#L211-L252) | Isaac Lab | 7.5 | 结构式　Δt(Tᵥ + 0.5Tω + 0.125R腾空 − C运动 − C接触) | 密集 | 机体状态、关节等。地形高度裁至 ±1 | 12 维关节位置偏移，缩放 0.5，未统一限幅 | 回合 · 20 ms | 机身非法接触终止，20 秒截断 |
| [Two-room GridWorld](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) · [细节](https://arxiv.org/pdf/1707.04175#page=11) | 多任务 | 3.5 | −0.1 − 0.5I(撞墙) + I(到达目标) | 步成本 + 终点 | 网格位置、上一步动作和奖励。位置受地图约束 | 离散 5，四向或停留 | 回合 · 定步 | 到达目标终止 |
| [3D Mazes](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) · [细节](https://arxiv.org/pdf/1707.04175#page=11) | 多任务 | 7.0 | 结构式　Σⱼ wⱼI(收集物品 j) | 事件得分 | 第一视角 RGB 3×84×84，输入缩放未列 | 离散组合，动作表依关卡 | 回合 · 定步 | 收集目标后换起点，时限由关卡指定 |
| [3D Navigation & Memory](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) · [细节](https://arxiv.org/pdf/1707.04175#page=11) | 多任务 | 8.0 | 结构式　Σⱼ wⱼI(完成子目标 j) | 事件得分 | 第一视角 RGB 3×84×84，输入缩放未列 | 离散组合，动作表依关卡 | 回合 · 定步 | 按关卡要求收集、返回起点或寻找目标 |
| [Laser-tag](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) · [细节](https://arxiv.org/pdf/1707.04175#page=11) | 多任务 | 8.5 | 结构式　Δ关卡分数，标记对手及收集物品 | 事件得分 | 第一视角 RGB 3×84×84，输入缩放未列 | 离散组合，动作表依关卡 | 回合 · 定步 | 按关卡结算，时限由关卡指定 |
| [历史订单执行（EPPO）](https://arxiv.org/pdf/2205.09284) · [细节](https://arxiv.org/pdf/2205.09284#page=6) | 历史回放 | 7.5 | 结构式　PA(相对 TWAP) − C市场冲击 | 成交反馈 | 剩余量、剩余时间、行情，特征界限未核实 | 订单执行决策，档位未核实 | 有限时域 · 定步 | 订单窗口结束 |
| [Queue-SMDP（建议自定义）](https://gymnasium.farama.org/api/env/) · [细节](https://simpy.readthedocs.io/en/latest/topical_guides/time_and_scheduling.html) | 事件驱动 | 7.0 | 建议式　−∫<sub>t</sub><sup>t+Δt</sup> q(u)du − C服务 − C丢弃 | 区间累计 | 队长 0…Q，剩余服务时间及 Δt ≥ 0 | 离散 k 个调度方案 | 持续 · 事件驱动 | 在到达、完工等事件决策，观测窗口可截断 |

**读表方法**　ℝⁿ 表示声明为 n 维无界实数空间，实际观测仍受物理约束。±b 表示 [−b,b]。I(条件) 取 0 或 1。Δ 是这一步结束值减开始值。结构式概括已知奖励项，建议式用于自定义实验，均不推断未披露的权重。[下载奖励与空间定义](data/task_math.csv)。

- **控制任务**　a 是动作，∥a∥² 为动作分量平方和，∥a∥₁ 为绝对值之和。vₓ 是前向速度，H 表示动作后处于健康范围，F 是外部接触力。LunarLander 的 Φ = −100(∥位置∥ + ∥速度∥ + ∣倾角∣) + 10 × 着地脚数，m、s 为主引擎和侧引擎功率。
- **版本差异**　[Humanoid-v4](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v4.py) 默认观测 376 维，没有接触成本，默认在失稳终止步仍有 5 分存活奖。[v5](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v5.py) 为 348 维，恢复接触成本，仅健康步加 5 分。两者动作均为 17 维。MiniGrid 的 [N4-S5-v1](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/__init__.py#L355-L366) 对应四间房，旧版 v0 实际注册为六间，不能用 v0 替代 v1。
- **网格和像素**　MiniGrid 的 t 从 1 起计。独热网格加朝向为 984 维。[ALE v5](https://ale.farama.org/environments/seaquest/) 每 4 帧决策一次，默认以 0.25 的概率沿用上一动作。表中为原始 RGB，Seaquest 的 84 像素方案输入为 4×84×84 的灰度帧，除以 255 后范围为 [0,1]。
- **机器人**　d 为目标距离，θ 为姿态误差。D、A 为接近和对齐得分，E 为能耗项。Tᵥ、Tω 为线速度和角速度的跟踪得分 exp(−误差平方和 / 0.25)，τ 是关节力矩。R、B、C 分别表示对应奖励、额外奖励和代价。[Isaac Gym](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/base/vec_task.py) 使用所列上游实现及配置示例。截止步数按配置预算展示，各论文可另设重置规则。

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

### 从 40 项任务中找出重复考察的能力

Hopper 和 Humanoid 的关节数相差很大，却都要求智能体在运动中维持平衡。HalfCheetah 同样使用连续动作，但外部采样时间到了，任务仍可继续。这让它更适合检验时间截断处的价值估计。把这类区别逐项列出，得到下列九列。表中数字是任务数，一项任务可以出现在多行。

| 考察能力 | 直接 | 部分 | 代表任务 | 可检验的问题 |
| --- | --- | --- | --- | --- |
| 运动平衡 | 9 | 5 | Walker2d、Ant、Humanoid | 动作标准差和边界处理会改变步态吗 |
| 长程探索 | 2 | 9 | MultiRoom N4、N6 | 提高熵系数或加入访问计数奖励，能否更早首次到达目标 |
| 视觉噪声 | 7 | 3 | Pong、Seaquest | 帧堆叠和卷积能否利用物体运动信息 |
| 动力学迁移 | 1 | 14 | Humanoid-DR | 冻结策略后，质量或摩擦变化时能否保持平衡 |
| 地图迁移 | 1 | 6 | DistShift1 → 2 | 冻结策略换布局后能否继续避险 |
| 精细操作 | 8 | 1 | Hand、ShadowHand | 动作尺度和目标误差怎样影响接触控制 |
| 持续任务 | 5 | 0 | Pendulum、HalfCheetah、Hand | 外部时间截断时是否正确保留末状态价值 |
| 事件时钟 | 1 | 1 | Queue-SMDP | 决策间隔变化时，折扣和累计奖励怎样定义 |
| 历史漂移 | 1 | 1 | 历史订单回放 | 按时间留出测试，换一段时期表现怎样 |

### 这台机器最少要跑几项

每一列至少选一项能**直接考察**它的任务，再让所选任务总数尽可能少。部分覆盖不相加。例如 MultiRoom 的训练地图会变，但没有预先划分不同分布的训练图和测试图时，无法单独验证地图迁移。

**现有软件和硬件下，5 项可覆盖已确认能直接测试的 5 列。** 在 Core Ultra 9 275HX、RTX 5070 Laptop 8 GB 的平台上，用 CPU 逐项检查了环境创建、重置和一步交互。按目录中的确切版本匹配，20 项通过，两张 DistShift 地图合为一项。它们各自最多直接覆盖一列，因此至少需要 5 项。一个可选组合是 **Humanoid-v5、MultiRoom-N6、Seaquest、DistShift、Pendulum**。如要在持续运动中检验截断，可把 Pendulum 换成 HalfCheetah。

[一步交互记录](data/coverage_probe_plan.csv)只验证环境接口，完整训练还要检查网络、封装和预算。MiniGrid 3.0.0 注册的 N4-S5-v0 实际有六个房间，未注册的 N4-S5-v1 才是四个房间。若 N6 在多个种子上都没有成功样本，可先用四房间任务检查探索奖励，再用 N6 检验效果能否保持，两者分开计分。

**把目标扩大到全部 9 列，按矩阵最少需要 7 项。** 长程探索、视觉噪声、动力学迁移、地图迁移、精细操作、事件时钟、历史漂移这七列在表中没有任何一行能直接兼顾两列，因而至少各需一项。上面的组合把 Humanoid 换成带动力学迁移测试的 Humanoid-DR，把 Pendulum 换成 HandManipulateBlockDense 同时测精细操作与持续任务，再补 Queue-SMDP 和历史订单回放，恰好达到下限。

按[覆盖矩阵的编码](data/task_roles.csv)和[最小集合计算](report/coverage_plan.py)，达到该下限的组合共 112 种。这里最小化的是任务数，未按训练时间排序。完整方案还需要定义动力学扰动区间、配置手部模拟器、实现变间隔队列并取得按时间留出的历史数据。九列也未细分双臂协作、投掷等专项能力。

### 为什么先选三项，再加一项迁移和两项验证

- **核心三项**分别改变 PPO 面对的主要困难。Humanoid 暴露输入量纲与连续动作的影响，MultiRoom-N6 检验极少成功时的探索，Seaquest 检验像素表示与动作噪声。只看这三列，三项已达到最少数量。
- **DistShift** 增加第四列，先在原图训练，再冻结策略换图。**BipedalWalker** 用来检查连续动作参数化并选择 P4，**LunarLander** 用来复核低维离散控制。两者增加了对照，没有增加新的直接覆盖列。
- **现有六项实验直接覆盖 4/9。** 要补齐当前可交互的第五列，优先补持续任务。动力学迁移、精细操作、事件时钟和历史漂移还要各自安排验证。覆盖某列只表示实验能提出这个问题，效果仍要看结果。

<details markdown="1">
<summary>核对选型 · 40 项任务 × 9 种能力的逐项矩阵</summary>

**●** 直接考察，**◐** 部分涉及或需要额外协议，**—** 未直接考察。只将实心圆计入最小集合。

| 能力矩阵 | 定位 | 运动平衡 | 长程探索 | 视觉噪声 | 动力学迁移 | 地图迁移 | 精细操作 | 持续任务 | 事件时钟 | 历史漂移 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) | 候选 | ◐ | — | — | — | — | — | — | — | — |
| [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) | 候选 | ◐ | — | — | — | — | — | ● | — | — |
| [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) | 验证 | ◐ | — | — | — | — | — | — | — | — |
| [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) | 验证 | ● | — | — | — | — | — | — | — | — |
| [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) | 候选 | ◐ | — | — | — | — | — | ● | — | — |
| [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) | 候选 | ◐ | — | — | — | — | — | ● | — | — |
| [Hopper-v5](https://gymnasium.farama.org/environments/mujoco/hopper/) | 候选 | ● | — | — | — | — | — | — | — | — |
| [Walker2d-v5](https://gymnasium.farama.org/environments/mujoco/walker2d/) | 候选 | ● | — | — | ◐ | — | — | — | — | — |
| [Ant-v5](https://gymnasium.farama.org/environments/mujoco/ant/) | 候选 | ● | — | — | — | — | — | — | — | — |
| [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | 核心 | ● | — | — | ◐ | — | — | — | — | — |
| [Humanoid-DR (自定义)](https://proceedings.mlr.press/v157/zhao21b/zhao21b.pdf) | 待扩展 | ● | — | — | ● | — | — | — | — | — |
| [MiniGrid-MultiRoom-N2-S4-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | 候选 | — | ◐ | — | — | ◐ | — | — | — | — |
| [MiniGrid-MultiRoom-N4-S5-v1](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | 候选 | — | ● | — | — | ◐ | — | — | — | — |
| [MiniGrid-MultiRoom-N6-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | 核心 | — | ● | — | — | ◐ | — | — | — | — |
| [MiniGrid-DistShift1 → 2-v0](https://minigrid.farama.org/environments/minigrid/DistShiftEnv/) | 扩展 | — | — | — | — | ● | — | — | — | — |
| [HandManipulateBlockDense-v1](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block/) | 待扩展 | — | — | — | ◐ | — | ● | ● | — | — |
| [ALE/Pong-v5](https://ale.farama.org/environments/pong/) | 候选 | — | — | ● | — | — | — | — | — | — |
| [ALE/Breakout-v5](https://ale.farama.org/environments/breakout/) | 候选 | — | — | ● | — | — | — | — | — | — |
| [ALE/SpaceInvaders-v5](https://ale.farama.org/environments/space_invaders/) | 候选 | — | — | ● | — | — | — | — | — | — |
| [ALE/BeamRider-v5](https://ale.farama.org/environments/beam_rider/) | 候选 | — | — | ● | — | — | — | — | — | — |
| [ALE/Alien-v5](https://ale.farama.org/environments/alien/) | 候选 | — | ◐ | ● | — | — | — | — | — | — |
| [ALE/Amidar-v5](https://ale.farama.org/environments/amidar/) | 候选 | — | ◐ | ● | — | — | — | — | — | — |
| [ALE/Seaquest-v5](https://ale.farama.org/environments/seaquest/) | 核心 | — | — | ● | — | — | — | — | — | — |
| [ShadowHand](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/shadow_hand.py) | 候选 | — | — | — | ◐ | — | ● | — | — | — |
| [AllegroHand](https://arxiv.org/html/2407.20230v1) | 候选 | — | — | — | ◐ | — | ● | — | — | — |
| [AllegroKuka Regrasping](https://arxiv.org/html/2407.20230v1) | 候选 | — | ◐ | — | ◐ | — | ● | — | — | — |
| [AllegroKuka Reorientation](https://arxiv.org/html/2407.20230v1) | 候选 | — | — | — | ◐ | — | ● | — | — | — |
| [AllegroKuka Throw](https://arxiv.org/html/2407.20230v1) | 候选 | — | ◐ | — | ◐ | — | ● | — | — | — |
| [Two-Arms Reorientation](https://arxiv.org/html/2603.01741v1) | 候选 | — | — | — | ◐ | — | ● | — | — | — |
| [FrankaCubePush](https://arxiv.org/html/2603.01741v1) | 候选 | — | — | — | ◐ | — | ◐ | — | — | — |
| [FrankaCubeStack](https://arxiv.org/html/2603.01741v1) | 候选 | — | ◐ | — | ◐ | — | ● | — | — | — |
| [Isaac Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/humanoid.py) | 候选 | ● | — | — | ◐ | — | — | — | — | — |
| [Anymal](https://arxiv.org/html/2603.01741v1) | 候选 | ● | — | — | ◐ | — | — | — | — | — |
| [ANYmal-C Rough](https://github.com/isaac-sim/IsaacLab/tree/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_c) | 候选 | ● | — | — | ◐ | — | — | — | — | — |
| [Two-room GridWorld](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 候选 | — | ◐ | — | — | ◐ | — | — | — | — |
| [3D Mazes](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 候选 | — | ◐ | ◐ | — | ◐ | — | — | — | — |
| [3D Navigation & Memory](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 候选 | — | ◐ | ◐ | — | ◐ | — | — | — | — |
| [Laser-tag](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 候选 | — | — | ◐ | — | — | — | — | — | — |
| [历史订单执行（EPPO）](https://arxiv.org/pdf/2205.09284) | 待扩展 | — | — | — | — | — | — | — | ◐ | ● |
| [Queue-SMDP（建议自定义）](https://gymnasium.farama.org/api/env/) | 待扩展 | — | — | — | — | — | — | ● | ● | ◐ |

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

同样是约 8 分钟，LunarLander 能检查低维控制和特征尺度，DistShift 能检查换图迁移。MultiRoom-N6 与 Humanoid 的难度相近，前者用时约一半，考察的却是稀疏探索。按这组预算，三项核心任务合计每种子约 595.8 分钟，Seaquest CNN 约占 81%。因此可以先在便宜的任务上检验优化和探索假设，把长训练留给确实需要像素输入的问题。 图中的时间按各自训练预算计算，不能解释成学会任务所需的时间。

图中 8 个点来自 FreeRL 在 Intel Core Ultra 9 275HX 上的单线程 CPU 训练，含每次更新后的在线评估。Seaquest 使用 P4 + CNN，其余使用 P4。CartPole 与 Pendulum 只补充计时。机器和软件版本见[附录 B](#sec10)。

难度是本研究使用的主观量表。每项 0、0.5、1、1.5、2 分，总分为五项之和。0 表示在当前协议下几乎不构成障碍，1 表示普通策略需要处理，2 表示核心瓶颈。控制看动作协调，探索看正奖励是否容易到达，观测看信息压缩与记忆，不确定性包括外界噪声和分布偏移，时序看长期决策与子目标。算力成本另列。

<a id="public-hardware"></a>

### 起步资源与公开用时

**优先列出能查到的纯 CPU 训练实例。** 对只有 GPU 记录的任务，列出公开运行的主机配置。起步资源表示有案例可查，不能据此认定硬件下限。点击设备下的实现名可查原始记录，数字链接指向其余运行。FreeRL 的计时单独列出，不能用两列的时间直接计算硬件加速比。

- **单项记录**来自训练日志、项目基准或原论文。Isaac Gym 的时间对应论文中各自的训练目标。BipedalWalker 有纯 CPU 记录，型号未披露，另有 [SB3 使用 Tesla T4](https://github.com/danielsolo707/BipedalWalker-PPO/blob/main/README.md) 跑 100 万步约 35 分钟的案例。
- **系列或设备池**只提供范围。[SLM-Lab](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) 的 MuJoCo 系列参考为 L4 / A10G、1–4 小时。[MultiRoom 论文表 6](https://arxiv.org/pdf/2611.07934#page=19)逐任务报告时长，机器包括 i7-12700H 笔记本和两台双 Xeon Gold 5217、双 Quadro RTX 8000 服务器，未指定各任务在哪台机器跑。
- **机器人任务**的五项系列参考来自 [CPO 论文附录 A.6](https://arxiv.org/html/2603.01741v1)。每个条件约 200 亿步，1–4 天是设备池中的总体范围。另有 [ANYmal-C 社区短训练](https://github.com/JkayAy/isaac-lab-rl-workspace)使用 RTX 5060 Laptop，项目只列 64 个环境、1,000 轮，不能将两者相乘当作总步数。
- **未核实**表示缺少对应任务的公开设备依据。Atari 的卡数指主机识别到的数量。[Seaquest 如何在约 40 分钟内完成近千万步](#sea-throughput)另做拆解。

| 环境 | 任务族 | 定位 | 控制 | 探索 | 观测 | 不确定性 | 时序 | 总分 | 起步资源 · 公开案例 | 公开用时与步数 | FreeRL 用时与步数 | 保留或暂缓理由 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 · [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) | 经典控制 | 候选 | 0.5 | 0 | 0.5 | 0.5 | 0.5 | 2.0 | i7-14700KF · 4 个能效核<br>[SheepRL 测 SB3](https://pypi.org/project/sheeprl/1.0.0rc7/) | 21.7 ± 0.11 秒<br>65,536 步 | 0.98 分 · 实测<br>204,800 步 | 短期平衡可快速排查动作索引和终止信号 |
| 02 · [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) | 经典控制 | 候选 | 1 | 0.5 | 0.5 | 0.5 | 0.5 | 3.0 | i9-10885H · CPU<br>[RLtools C++](https://jmlr.org/papers/volume25/24-0248/24-0248.pdf#page=4) | 0.54 秒<br>300,000 步 | 2.12 分 · 实测<br>409,600 步 | 检查有界力矩和时间截断 |
| 03 · [LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) | Box2D | 验证 | 1 | 1 | 0.5 | 1 | 1 | 4.5 | M1 Pro · CPU<br>[rl-lab / SB3](https://github.com/niharmaddina/rl-lab#results) · [2](https://github.com/niharmaddina/rl-lab/blob/main/results/summary.json) | 约 12 分钟<br>1,000,000 步 | 8.33 分 · 实测<br>1,024,000 步 | 离散控制与数值稳定性 |
| 04 · [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) | Box2D | 验证 | 1.5 | 1 | 0.5 | 1.5 | 1.5 | 6.0 | CPU · 型号未列<br>[CleanRL](https://wandb.ai/openrlbenchmark/cleanrl/runs/3vvh0uu8/overview) · [2](https://wandb.ai/openrlbenchmark/cleanrl/runs/264nqrdx/overview) | 约 199 分 8 秒<br>7,999,488 步 | 41.58 分 · 实测<br>4,096,000 步 | 验证连续 PPO 并选择 P4 动作参数化 |
| 05 · [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) | MuJoCo | 候选 | 1 | 0.5 | 0.5 | 0.5 | 0.5 | 3.0 | L4 / A10G · 系列<br>[SLM-Lab PPO](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) | 单项用时未列<br>4,000,000 步 | 未计时 | 核心组覆盖一般运动优化。可另验持续运动 |
| 06 · [HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/) | MuJoCo | 候选 | 1.5 | 0.5 | 0.5 | 0.5 | 1 | 4.0 | Core Ultra 5 125H · CPU<br>[pai-robotics-lab](https://github.com/gtfrans2re/pai-robotics-lab/blob/main/docs/results.md) | 约 11 分钟<br>1,000,000 步 | 未计时 | 基础连续控制可省略。持续运动需另测 |
| 07 · [Hopper-v5](https://gymnasium.farama.org/environments/mujoco/hopper/) | MuJoCo | 候选 | 1.5 | 1 | 0.5 | 0.5 | 1 | 4.5 | L4 / A10G · 系列<br>[SLM-Lab PPO](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) | 单项用时未列<br>4,000,000 步 | 未计时 | 单足平衡留作不同形态的复核 |
| 08 · [Walker2d-v5](https://gymnasium.farama.org/environments/mujoco/walker2d/) | MuJoCo | 候选 | 2 | 1 | 0.5 | 0.5 | 1.5 | 5.5 | L4 / A10G · 系列<br>[SLM-Lab PPO](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) | 单项用时未列<br>10,000,000 步 | 25–62.5 分 · 估计<br>3,000,000 步 | 双足平衡与核心任务重叠 |
| 09 · [Ant-v5](https://gymnasium.farama.org/environments/mujoco/ant/) | MuJoCo | 候选 | 2 | 1 | 1 | 0.5 | 1.5 | 6.0 | L4 / A10G · 系列<br>[SLM-Lab PPO](https://slm-lab.gitbook.io/slm-lab/benchmark-results/continuous-benchmark) | 单项用时未列<br>10,000,000 步 | 未计时 | 四足形态可用于扩展 |
| 10 · [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | MuJoCo | 核心 | 2 | 1.5 | 1.5 | 0.5 | 2 | 7.5 | Core Ultra 5 125H · CPU<br>[pai-robotics-lab](https://github.com/gtfrans2re/pai-robotics-lab/blob/main/docs/results.md) | 约 11 分钟<br>1,000,000 步 | 74.95 分 · 实测<br>5,001,216 步 | 全身协调与密集反馈 |
| 11 · [Humanoid-DR (自定义)](https://proceedings.mlr.press/v157/zhao21b/zhao21b.pdf) | MuJoCo | 待扩展 | 2 | 1.5 | 1.5 | 2 | 2 | 9.0 | 未核实 | — | 138.89–555.56 分 · 估计<br>5,000,000 步 | 需要额外规定质量摩擦和重力的训练与测试区间 |
| 12 · [MiniGrid-MultiRoom-N2-S4-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | MiniGrid | 候选 | 0.5 | 0.5 | 1 | 0.5 | 1 | 3.5 | 未核实 | — | 未计时 | 定位转向和开门能力 |
| 13 · [MiniGrid-MultiRoom-N4-S5-v1](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | MiniGrid | 候选 | 0.5 | 1.5 | 1.5 | 1 | 1.5 | 6.0 | i7-12700H 或服务器 · 设备池<br>[SB3 · 表 6](https://arxiv.org/pdf/2611.07934#page=19) | 43–44 分钟<br>2,000,000 步 | 33.33–100 分 · 估计<br>3,000,000 步 | N6 成功过少时的中等难度对照 |
| 14 · [MiniGrid-MultiRoom-N6-v0](https://minigrid.farama.org/environments/minigrid/MultiRoomEnv/) | MiniGrid | 核心 | 0.5 | 2 | 1.5 | 1 | 2 | 7.0 | i7-12700H 或服务器 · 设备池<br>[SB3 · 表 6](https://arxiv.org/pdf/2611.07934#page=19) | 44–56 分钟<br>2,000,000 步 | 37.16 分 · 实测<br>3,000,320 步 | 长程稀疏探索与记忆 |
| 15 · [MiniGrid-DistShift1 → 2-v0](https://minigrid.farama.org/environments/minigrid/DistShiftEnv/) | MiniGrid | 扩展 | 0.5 | 1 | 1.5 | 2 | 1 | 6.0 | 未核实 | — | 8.72 分 · 实测<br>501,760 步 | 冻结后换布局测试地图迁移 |
| 16 · [HandManipulateBlockDense-v1](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block/) | Robotics | 待扩展 | 2 | 1.5 | 1.5 | 1 | 1.5 | 7.5 | 未核实 | — | 208.33–833.33 分 · 估计<br>5,000,000 步 | 目标条件下的精细操作和持续控制 |
| 17 · [ALE/Pong-v5](https://ale.farama.org/environments/pong/) | ALE | 候选 | 0.5 | 0.5 | 1.5 | 0.5 | 0.5 | 3.5 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/21v3a09m/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/amfkpzlr/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/r8087xom/overview) | 平均 38 分 34 秒<br>9,999,360 步 | 未计时 | 追踪运动物体与击球 |
| 18 · [ALE/Breakout-v5](https://ale.farama.org/environments/breakout/) | ALE | 候选 | 0.5 | 1 | 1.5 | 0.5 | 1 | 4.5 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/2g5hdck1/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/h5ms5y31/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/k8a4vzeg/overview) | 平均 44 分 21 秒<br>9,999,360 步 | 未计时 | 挡板控制与延迟得分 |
| 19 · [ALE/SpaceInvaders-v5](https://ale.farama.org/environments/space_invaders/) | ALE | 候选 | 0.5 | 1 | 1.5 | 0.5 | 1.5 | 5.0 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/agaq7cwu/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/35t20i0w/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/aiyu9yb9/overview) | 平均 41 分 24 秒<br>9,999,360 步 | 未计时 | 闪避与目标选择 |
| 20 · [ALE/BeamRider-v5](https://ale.farama.org/environments/beam_rider/) | ALE | 候选 | 1 | 1.5 | 1.5 | 0.5 | 1.5 | 6.0 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/1s84w5py/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/20sc4r4e/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/3owe213m/overview) | 平均 44 分 10 秒<br>9,999,360 步 | 未计时 | 多车道动态决策 |
| 21 · [ALE/Alien-v5](https://ale.farama.org/environments/alien/) | ALE | 候选 | 1 | 1.5 | 1.5 | 0.5 | 2 | 6.5 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/127n1qqw/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/35t7dx9k/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/3toambny/overview) | 平均 52 分 49 秒<br>9,999,360 步 | 未计时 | 迷宫路径规划与逃避 |
| 22 · [ALE/Amidar-v5](https://ale.farama.org/environments/amidar/) | ALE | 候选 | 1 | 1.5 | 2 | 0.5 | 2 | 7.0 | RTX 3060 Ti × 2 主机<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/3086gfjf/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/pn9ncfmq/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/13osakz2/overview) | 平均 44 分 54 秒<br>9,999,360 步 | 未计时 | 覆盖路线与风险权衡 |
| 23 · [ALE/Seaquest-v5](https://ale.farama.org/environments/seaquest/) | ALE | 核心 | 1 | 1.5 | 2 | 1.5 | 2 | 8.0 | RTX 3060 Ti × 2 主机，仅 GPU 0 观测到负载<br>[CleanRL JAX](https://wandb.ai/openrlbenchmark/envpool-atari/runs/37wpterm/overview) · [2](https://wandb.ai/openrlbenchmark/envpool-atari/runs/3hx5wpyj/overview) · [3](https://wandb.ai/openrlbenchmark/envpool-atari/runs/13a17pzl/overview) | 平均 40 分 16 秒<br>9,999,360 步 | 483.68 分 · 实测<br>5,001,216 步 | 像素决策与动作噪声及氧气管理 |
| 24 · [ShadowHand](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/shadow_hand.py) | Isaac Gym | 候选 | 2 | 1.5 | 1.5 | 1.5 | 1.5 | 8.0 | NVIDIA A100 × 1<br>[Isaac Gym 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/28dd2c7955ce926456240b2ff0100bde-Paper-round2.pdf) | 约 35 分钟<br>步数未列 | 未计时 | 多指接触与物体重定向 |
| 25 · [AllegroHand](https://arxiv.org/html/2407.20230v1) | Isaac Gym | 候选 | 2 | 1.5 | 1.5 | 1 | 1.5 | 7.5 | NVIDIA A100 × 1<br>[Isaac Gym 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/28dd2c7955ce926456240b2ff0100bde-Paper-round2.pdf) | 未列单一耗时<br>步数未列 | 未计时 | 另一种手部结构 |
| 26 · [AllegroKuka Regrasping](https://arxiv.org/html/2407.20230v1) | Isaac Gym | 候选 | 2 | 2 | 1.5 | 1.5 | 2 | 9.0 | A100 等 · 设备池<br>[CPO 论文](https://arxiv.org/html/2603.01741v1) · [2](https://arxiv.org/html/2407.20230v1) | 系列约 1–4 天<br>20,000,000,000 步 | 未计时 | 换抓与长程操控 |
| 27 · [AllegroKuka Reorientation](https://arxiv.org/html/2407.20230v1) | Isaac Gym | 候选 | 2 | 2 | 2 | 1.5 | 2 | 9.5 | A100 等 · 设备池<br>[CPO 论文](https://arxiv.org/html/2603.01741v1) · [2](https://arxiv.org/html/2407.20230v1) | 系列约 1–4 天<br>20,000,000,000 步 | 未计时 | 机械臂与灵巧手协同 |
| 28 · [AllegroKuka Throw](https://arxiv.org/html/2407.20230v1) | Isaac Gym | 候选 | 2 | 2 | 1.5 | 1.5 | 2 | 9.0 | A100 等 · 设备池<br>[CPO 论文](https://arxiv.org/html/2603.01741v1) · [2](https://arxiv.org/html/2407.20230v1) | 系列约 1–4 天<br>20,000,000,000 步 | 未计时 | 投掷时机与释放 |
| 29 · [Two-Arms Reorientation](https://arxiv.org/html/2603.01741v1) | Isaac Gym | 候选 | 2 | 2 | 2 | 2 | 2 | 10.0 | A100 等 · 设备池<br>[CPO 论文](https://arxiv.org/html/2603.01741v1) · [2](https://arxiv.org/html/2407.20230v1) | 系列约 1–4 天<br>20,000,000,000 步 | 未计时 | 双臂协同与接触 |
| 30 · [FrankaCubePush](https://arxiv.org/html/2603.01741v1) | Isaac Gym | 候选 | 1.5 | 1 | 1.5 | 1 | 1.5 | 6.5 | A100 等 · 设备池<br>[CPO 论文](https://arxiv.org/html/2603.01741v1) | 系列约 1–4 天<br>20,000,000,000 步 | 未计时 | 物体推进 |
| 31 · [FrankaCubeStack](https://arxiv.org/html/2603.01741v1) | Isaac Gym | 候选 | 2 | 1.5 | 1.5 | 1 | 1.5 | 7.5 | NVIDIA A100 × 1<br>[Isaac Gym 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/28dd2c7955ce926456240b2ff0100bde-Paper-round2.pdf) | 少于 25 分钟<br>步数未列 | 未计时 | 抓取和堆叠 |
| 32 · [Isaac Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/humanoid.py) | Isaac Gym | 候选 | 2 | 1 | 1.5 | 1 | 1.5 | 7.0 | NVIDIA A100 × 1<br>[Isaac Gym 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/28dd2c7955ce926456240b2ff0100bde-Paper-round2.pdf) | 少于 4 分钟<br>步数未列 | 未计时 | 并行人体仿真。与 MuJoCo 评分分开 |
| 33 · [Anymal](https://arxiv.org/html/2603.01741v1) | Isaac Gym | 候选 | 1.5 | 1 | 1 | 1 | 1.5 | 6.0 | NVIDIA A100 × 1<br>[Isaac Gym 论文](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/28dd2c7955ce926456240b2ff0100bde-Paper-round2.pdf) | 少于 2 分钟<br>步数未列 | 未计时 | 四足行走与大规模采样 |
| 34 · [ANYmal-C Rough](https://github.com/isaac-sim/IsaacLab/tree/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_c) | Isaac Lab | 候选 | 2 | 1 | 1.5 | 1.5 | 1.5 | 7.5 | RTX 5060 Laptop · 8 GB<br>[RSL-RL 社区](https://github.com/JkayAy/isaac-lab-rl-workspace) | 用时未列 · 64 环境 × 1,000 轮<br>步数未列 | 未计时 | 粗糙地形训练与并行控制 |
| 35 · [Two-room GridWorld](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 多任务 | 候选 | 0.5 | 0.5 | 1 | 0.5 | 1 | 3.5 | 未核实 | — | 未计时 | 跨房间导航和知识共享 |
| 36 · [3D Mazes](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 多任务 | 候选 | 1 | 1.5 | 2 | 1 | 1.5 | 7.0 | 未核实 | — | 未计时 | 多任务视觉导航 |
| 37 · [3D Navigation & Memory](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 多任务 | 候选 | 1 | 1.5 | 2 | 1.5 | 2 | 8.0 | 未核实 | — | 未计时 | 视觉与长期记忆 |
| 38 · [Laser-tag](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf) | 多任务 | 候选 | 1 | 2 | 2 | 1.5 | 2 | 8.5 | 未核实 | — | 未计时 | 对抗和反应速度 |
| 39 · [历史订单执行（EPPO）](https://arxiv.org/pdf/2205.09284) | 历史回放 | 待扩展 | 1 | 1 | 1.5 | 2 | 2 | 7.5 | 未核实 | — | 未计时 | 按时间留出评估历史非平稳性 |
| 40 · [Queue-SMDP（建议自定义）](https://gymnasium.farama.org/api/env/) | 事件驱动 | 待扩展 | 1 | 1 | 1 | 2 | 2 | 7.0 | 未核实 | — | 4.17–16.67 分 · 估计<br>500,000 步 | 事件时钟及持续运营 |

[公开硬件、来源与限制](data/public_hardware.csv) · [逐项计时依据](data/resource_evidence.csv) · [两个经典任务的原始用时](data/classic_timing.csv) · [吞吐假设表](data/source/laptop_budget.csv) · [五维难度与九项能力](data/candidates.csv)。情景估计的上下界按预算步数除以假设的最快和最慢吞吐，再除以 60。N4、Walker2d 的估计不能移作 N6、BipedalWalker 的实测时间。

<details markdown="1">
<summary>排期参考 · 每百万步用时、五种子成本及并发假设</summary>

| 任务与网络 | 难度 / 10 | 种子数 | 每种子步数 | 实测分钟 ± SD | 分 / 百万步 | 5 种子估计进程小时 | 最值得验证的问题 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LunarLander | 4.5 | 5 | 1,024,000 | 8.3 ± 1.2 | 8.1 | 0.69 | 离散控制和输入量纲 |
| DistShift | 6.0 | 5 | 501,760 | 8.7 ± 0.7 | 17.4 | 0.73 | 换地图后还会避险吗 |
| MultiRoom N6 | 7.0 | 5 | 3,000,320 | 37.2 ± 2.4 | 12.4 | 3.10 | 首次成功、探索与记忆 |
| BipedalWalker | 6.0 | 5 | 4,096,000 | 41.6 ± 6.4 | 10.2 | 3.46 | 步态、动作分布与失败原因 |
| Humanoid | 7.5 | 5 | 5,001,216 | 74.9 ± 9.5 | 15.0 | 6.25 | 高维连续控制和更新稳定性 |
| Seaquest · CNN84 | 8.0 | 5 | 5,001,216 | 483.7 ± 40.6 | 96.7 | 40.31 | 图像、动作重复及长期得分 |
| Seaquest · MLP84 | 8.0 | 3 | 5,001,216 | 533.0 ± 23.8 | 106.6 | 44.42 | 同分辨率下的 MLP 对照 |

表按每个种子的实测平均分钟排序。除单列的 CNN84 外均用 P4。难度是五项能力的判断分，不能解释成单位时间收益。以[实际训练步数](data/costs.csv)折算每百万步分钟，便于把任务预算和每步开销分开看。五种子开销按平均分钟 × 5 ÷ 60 估计，反映进程工时。并发时实际等待时间还取决于资源竞争。所有行都含逐次线上评估，硬件与计时边界如下。

**FreeRL 主实验与 SB3 复跑均使用 CPU。** 每个训练进程用 1 个 PyTorch 计算线程。多个独立实验并行时，不同种子会竞争 CPU。FreeRL 的时间跨度从更新前在线评估至末次在线评估，包含期间的日志、保存与中途复评，排除后续最终 30 回合。SB3 复跑计时覆盖 learn 和其中的逐次在线评估，模型保存和冻结复评另计。并发负载不同，跨批次用时只作参考。

[笔记本吞吐情景](data/source/laptop_budget.csv)给出 DistShift 50 万步 3.33–10.42 分钟，Humanoid 500 万步 104.17–416.67 分钟，Seaquest 500 万步 138.89–416.67 分钟。最后一项假设 CPU 加 GPU，本轮则只用 CPU。资料里的 Walker2d、MultiRoom-N4 分别与本表的 BipedalWalker、N6 不同，不替换实测值。[组合预算](data/source/budget_scenarios.csv)按 3 类 × 4 种方法 × 5 个训练种子估算 2.6 亿步，需要 92.1–311.1 进程小时，另计 25% 开销后串行约 4.8–16.2 天。这组数字仅用于排期。

</details>

<a id="speed-samples"></a>

### Seaquest 训练成本与并行方式

| 实现与设备 | 吞吐量取样范围 | 训练步 / 秒 | 每种子约千万步的墙钟时间 |
| --- | --- | --- | --- |
| FreeRL · 275HX CPU | 5 个种子各 10,000,384 步 | 169 / 种子 | 16.46 小时 / 种子，实测 |
| FreeRL · RTX 5070 Laptop 单进程 | 第 6–24 次更新 | 357 / 种子 | 约 8.3 小时 / 种子，分段估计 |
| FreeRL · 同卡三个进程 | 每个进程 8 次更新 | 477 合计 | 约 17.5 小时跑完三个，短测外推 |
| CleanRL · EnvPool + JAX | 每种子 9,999,360 步 | 4,139 / 种子 | 40.27 分钟 / 种子，公开实测 |

FreeRL 正式成绩来自 CPU 训练。这里另外用 RTX 5070 Laptop 做了短测，短测副本不进入成绩表。CPU 用时累加两段训练，扣除两段之间的等待。GPU 单进程估计保留最初 24 次的实际时间，接着用第 6–24 次均值估算至第 2,442 次，再用第 2,445–2,454 次均值估算后半程。评估局长随策略变化，约 8–10 小时只适合排期。

**一个模型采样更快，与一批模型更快跑完，是两件事。** 三进程短测共采样 49,152 步，首个进程开始到最后一个完成用时 103.06 秒。表中合计吞吐量覆盖三个模型，无法直接和单个模型的速度相除。短测时 CPU 正式续训也在运行，显存与处理器负载会影响结果。

[逐次计时](data/seaquest_gpu_timing.csv) · [公开运行](data/seaquest_cleanrl_runs.csv) · [采样、更新与计分差异](#sea-throughput)。两种 FreeRL 短测均含逐次在线评估。CleanRL 直接统计训练中的整局得分。

<a id="sec03"></a>

## 03　哪些 PPO 设置可以跨任务沿用

先看公开实现有没有共识，再追问它们在哪些任务上分歧最大。SB3 提供算法，RL Baselines3 Zoo 提供任务配方，CleanRL 用独立脚本展示训练细节。Isaac Gym 和 Isaac Lab 还要分别读仿真任务配置和训练配置。

### 常见参数与例外

| 参数 | 取值与出现次数 | 对选型的启发 |
| --- | --- | --- |
| γ | 0.99（16/21） | Walker 与 Lunar 的 Zoo 配方更重视远期奖励。先看有效延迟，再决定是否增大 |
| λ | 0.95（17/21） | GAE 的起点接近，需与 γ 和轨迹长度一起看 |
| clip | 0.2（11/21）、0.1（4/21） | 连续控制常见 0.2，Atari 的几套配方用 0.1 |
| 熵 | 0（8/21）、0.01（9/21） | 两种起点都常见。离散动作数量、高斯动作维度和探索需求会改变熵的作用 |

统计对象为下表的外部配方，排除 FreeRL P4 和本报告独立复跑的 SB3。算法类默认值和具体任务脚本都作为可查条目，同一仓库可能贡献多行。只统计显式写出的值。频数描述这份样本，无法推算社区使用率，也不证明效果。

<details markdown="1">
<summary>查原始配方 · 采样量、优化器、折扣、熵和总训练步数</summary>

| 实现与场景 | LR | γ | λ | clip | N × T | 小批量 | 遍历或重复 | 熵 | 总交互步数 | 预算含义 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [FreeRL P4](../../config.py) | 3e−4 | 0.99 | 0.95 | 0.2 | 1 × 2048 | 256 | 6 轮 | 0 | 见分任务表 | 实测，每种子 |
| [Baselines PPO2 连续](https://github.com/openai/baselines/blob/master/baselines/ppo2/defaults.py) | 3e−4 退火 | 0.99 | 0.95 | 0.2 | 每环境 2048 | 全批分 32 份 | 10 轮 | 0 | 100 万 | 命令行默认 |
| [Baselines PPO2 Atari](https://github.com/openai/baselines/blob/master/baselines/ppo2/defaults.py) | 2.5e−4 退火 | 0.99 | 0.95 | 0.1 | 每环境 128 | 全批分 4 份 | 4 轮 | 0.01 | 100 万 | 命令行默认 |
| [SB3 2.8.0 默认](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) | 3e−4 | 0.99 | 0.95 | 0.2 | 每环境 2048 | 64 | 10 轮 | 0 | 由 learn 指定 | 算法类无统一总步数 |
| [Zoo Walker v3](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml#L86-L98) | 3e−4 | 0.999 | 0.95 | 0.18 | 32 × 2048 | 64 | 10 轮 | 0 | 500 万 | Zoo 目标，整批采样 |
| [Zoo Lunar v3](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml#L113-L122) | 继承默认 | 0.999 | 0.98 | 继承默认 | 16 × 1024 | 64 | 4 轮 | 0.01 | 100 万 | Zoo 目标，整批采样 |
| [CleanRL 连续](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) | 3e−4 | 0.99 | 0.95 | 0.2 | 1 × 2048 | 64 | 10 轮 | 0 | 100 万 | 脚本目标，向下取整 |
| [CleanRL Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py) | 2.5e−4 | 0.99 | 0.95 | 0.1 | 8 × 128 | 256 | 4 轮 | 0.01 | 1000 万 | 脚本目标，向下取整 |
| [ElegantRL 931642e 默认](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/train/config.py) | 6e−5 | 0.99 | 0.95 | 0.25 | 每环境 2048 | 128 | repeat 8 | 0.01 | 由示例指定 | 通用配置 |
| [ElegantRL Walker 单环境](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L203-L237) | 1e−4 | 0.97 | 0.93 | 0.25 | 1 × 4800 | 512 | repeat 32 | 0.02 | 80 万 | break_step 阈值 |
| [ElegantRL Walker 向量](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L259-L295) | 2e−4 | 0.98 | 0.93 | 0.25 | 4 × 1600 | 512 | repeat 32 | 0.02 | 80 万 | break_step 阈值 |
| [RSL-RL PPO 类默认](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py) | 1e−3 | 0.99 | 0.95 | 0.2 | 训练器指定 | 全批分 4 份 | 5 轮 | 0.01 | 由任务指定 | 类默认 |
| [Tianshou PPO 类默认](https://tianshou.org/en/stable/03_api/algorithm/modelfree/ppo.html) | 优化器指定 | 0.99 | 0.95 | 0.2 | 训练器指定 | 训练器指定 | 训练器指定 | 0.01 | 由训练器指定 | 类默认 |
| [RL Starter Files PPO](https://github.com/lcswillems/rl-starter-files/blob/master/scripts/train.py) | 1e−3 | 0.99 | 0.95 | 0.2 | 16 × 128 | 256 | 4 轮 | 0.01 | 1000 万 | 脚本默认 |
| [CleanRL Seaquest JAX](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py) | 2.5e−4 | 0.99 | 0.95 | 0.1 | 8 × 128 | 256 | 4 轮 | 0.01 | 1000 万 | JAX 脚本默认 |
| [Isaac Gym ShadowHand](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/train/ShadowHandPPO.yaml) | 5e−4 | 0.99 | 0.95 | 0.2 | 16384 × 8 | 32768 | 5 轮 | 0 | 6.5536 亿 | 按训练轮数上限推算 |
| [Isaac Gym Humanoid](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/train/HumanoidPPO.yaml) | 5e−4 | 0.99 | 0.95 | 0.2 | 4096 × 32 | 32768 | 5 轮 | 0 | 1.31072 亿 | 按训练轮数上限推算 |
| [Isaac Gym Anymal](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/train/AnymalPPO.yaml) | 3e−4 | 0.99 | 0.95 | 0.2 | 4096 × 24 | 32768 | 5 轮 | 0 | 9830.4 万 | 按训练轮数上限推算 |
| [Isaac Lab ANYmal-C Rough](https://github.com/isaac-sim/IsaacLab/blob/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_c/agents/rsl_rl_ppo_cfg.py) | 1e−3 | 0.99 | 0.95 | 0.2 | 4096 × 24 | 全批分 4 份 | 5 轮 | 0.005 | 1.47456 亿 | 按训练轮数上限推算 |
| [SB3 2.8.0 DistShift1](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) | 3e−4 | 0.99 | 0.95 | 0.2 | 1 × 2048 | 64 | 10 轮 | 0 | 501760 | 本报告复跑 |
| [SLM-Lab Lunar v3](https://github.com/kengz/SLM-Lab/blob/master/slm_lab/spec/benchmark_arc/ppo/ppo_box2d_arc.yaml) | Actor 5.65e−4 / Critic 5.58e−3 | 0.9914 | 0.9527 | 0.236 → 0.2 | 8 × 512 | 256 | 15 轮 | 1e−5 | 30 万 | ppo_lunar_arc 的 max_frame |
| [SLM-Lab Humanoid v5](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_spec.json) | 3e−4 | 0.99 | 0.95 | 0.2 | 16 × 2048 | 64 | 10 轮 | 0 | 1000 万 | 已发布训练配置的 max_frame |
| [SLM-Lab Seaquest v5](https://github.com/kengz/SLM-Lab/blob/master/slm_lab/spec/benchmark_arc/ppo/ppo_atari_arc.yaml) | 2.5e−4 | 0.99 | 0.95 | 0.1 | 16 × 128 | 256 | 4 轮 | 0.01 | 1000 万 | ppo_atari_arc 的 max_frame |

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

| 仓库及链接 | Stars | 查询日期 | 用途 |
| --- | --- | --- | --- |
| [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [10,783](https://api.github.com/repos/vwxyzjn/cleanrl) | 2026-12-13 | 单文件 PPO，便于逐行核对采样与损失 |
| [DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3) | [14,124](https://api.github.com/repos/DLR-RM/stable-baselines3) | 2026-12-13 | 模型、策略、向量环境和评估工具 |
| [DLR-RM/rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo) | [2,920](https://api.github.com/repos/DLR-RM/rl-baselines3-zoo) | 2026-12-13 | SB3 的训练配方、预训练模型与调参脚本 |
| [AI4Finance-Foundation/ElegantRL](https://github.com/AI4Finance-Foundation/ElegantRL) | [4,385](https://api.github.com/repos/AI4Finance-Foundation/ElegantRL) | 2026-12-13 | 本报告只分析提交 931642e |
| [thu-ml/tianshou](https://github.com/thu-ml/tianshou) | [11,078](https://api.github.com/repos/thu-ml/tianshou) | 2026-12-13 | 采集器、策略与训练器分层，支持双裁剪等选项 |
| [Denys88/rl_games](https://github.com/Denys88/rl_games) | [1,414](https://api.github.com/repos/Denys88/rl_games) | 2026-12-13 | 并行仿真训练，提供自适应 KL 调度器 |
| [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) | [3,194](https://api.github.com/repos/leggedrobotics/rsl_rl) | 2026-12-13 | 机器人连续控制，提供自适应步长与观测归一化 |
| [alex-petrenko/sample-factory](https://github.com/alex-petrenko/sample-factory) | [1,034](https://api.github.com/repos/alex-petrenko/sample-factory) | 2026-12-13 | 并行采样和学习，可调异步程度 |
| [pytorch/rl](https://github.com/pytorch/rl) | [3,654](https://api.github.com/repos/pytorch/rl) | 2026-12-13 | 组件化分布、采样器及 ClipPPOLoss |
| [lcswillems/rl-starter-files](https://github.com/lcswillems/rl-starter-files) | [728](https://api.github.com/repos/lcswillems/rl-starter-files) | 2026-12-13 | MiniGrid 参考训练入口，可配记忆网络 |
| [openai/baselines](https://github.com/openai/baselines) | [16,797](https://api.github.com/repos/openai/baselines) | 2026-12-13 | 经典 TensorFlow PPO2，按任务族设默认值 |
| [microsoft/EPPO](https://github.com/microsoft/EPPO) | [16](https://api.github.com/repos/microsoft/EPPO) | 2026-12-13 | 多策略研究实现，基于 Tianshou |
| [Naoki04/paper-cpo-code](https://github.com/Naoki04/paper-cpo-code) | [8](https://api.github.com/repos/Naoki04/paper-cpo-code) | 2026-12-13 | 多策略协同研究实现 |
| [jayeshs999/sapg](https://github.com/jayeshs999/sapg) | [88](https://api.github.com/repos/jayeshs999/sapg) | 2026-12-13 | 并行探索研究实现 |
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | [4,066](https://api.github.com/repos/danijar/dreamerv3) | 2026-12-13 | 其他方法 · 世界模型 |
| [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) | [1,018](https://api.github.com/repos/nicklashansen/tdmpc2) | 2026-12-13 | 其他方法 · 隐空间规划 |
| [isaac-sim/IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) | [2,946](https://api.github.com/repos/isaac-sim/IsaacGymEnvs) | 2026-12-13 | NVIDIA 并行仿真与 rl_games 的任务级配方 |
| [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab) | [8,846](https://api.github.com/repos/isaac-sim/IsaacLab) | 2026-12-13 | 机器人学习平台，支持 RSL-RL 等训练实现 |
| [Farama-Foundation/Minigrid](https://github.com/Farama-Foundation/Minigrid) | [2,555](https://api.github.com/repos/Farama-Foundation/Minigrid) | 2026-12-13 | 网格任务与观测包装器 |
| [Ruichu-Xia/minigrid-with-curiosity](https://github.com/Ruichu-Xia/minigrid-with-curiosity) | [0](https://api.github.com/repos/Ruichu-Xia/minigrid-with-curiosity) | 2026-12-13 | PPO-LSTM 和探索内奖的社区实验 |
| [jgioa/pdarl](https://github.com/jgioa/pdarl) | [0](https://github.com/jgioa/pdarl) | 2026-12-14 | AA-PDA 论文代码，含 PPO 对照 |
| [kengz/SLM-Lab](https://github.com/kengz/SLM-Lab) | [1,367](https://api.github.com/repos/kengz/SLM-Lab) | 2026-12-14 | 公开跨任务 benchmark、训练配方和模型指标 |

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

| 组 | LR | 熵 | 高斯均值 | 执行 | 环境 × 步 | GAE 额外分段 |
| --- | --- | --- | --- | --- | --- | --- |
| A · 固定 LR · 熵 0.01 | 固定 | 0.01 | tanh | clip | 1 × 2048 | 无 |
| E · 固定 LR · 熵 0.001 | 固定 | 0.001 | tanh | clip | 1 × 2048 | 无 |
| B · 固定 LR · 熵 0 | 固定 | 0.0 | tanh | clip | 1 × 2048 | 无 |
| C · 衰减 LR · 熵 0.01 | 分段衰减 | 0.01 | tanh | clip | 1 × 2048 | 无 |
| F · 衰减 LR · 熵 0.001 | 分段衰减 | 0.001 | tanh | clip | 1 × 2048 | 无 |
| D · 衰减 LR · 熵 0 | 分段衰减 | 0.0 | tanh | clip | 1 × 2048 | 无 |
| P2 · 线性均值 + clip | 固定 | 0.0 | 线性 | clip | 1 × 2048 | 无 |
| P3 · tanh 均值 + tanh | 固定 | 0.0 | tanh | tanh | 1 × 2048 | 无 |
| P4 · 线性均值 + tanh | 固定 | 0.0 | 线性 | tanh | 1 × 2048 | 无 |
| P4-E · P4 + 熵 0.001 | 固定 | 0.001 | 线性 | tanh | 1 × 2048 | 无 |
| V2 · 单环境 · GAE 256 | 固定 | 0.0 | 线性 | tanh | 1 × 2048 | 256 |
| V3 · 8 环境 × 256 | 固定 | 0.0 | 线性 | tanh | 8 × 256 | 256 |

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

| 等级 | 方法 | 建议起点 | 主要作用 | 适用限制 | 实验对应 | 来源 |
| --- | --- | --- | --- | --- | --- | --- |
| S | 旧策略对数概率 | 采样时保存并冻结 | 同一状态与原动作构造概率比 | 先验比值应约为 1。动作错位会污染策略梯度 | 已采用 | [PPO 原文](https://arxiv.org/abs/1707.06347) |
| S | 回合边界 | 终止与截断分开 | 仅真实终止关掉自举。外部截断用末状态 | 错误使用重置观测会把两局接在一起 | 已采用 | [Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) |
| S | GAE 边界 | 重置时清递推 | 不同环境分别沿时间计算 | 仅采满一批时仍保留末状态价值 | 已采用 | [SB3 缓冲区](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/common/buffers.py) |
| S | 连续动作概率 | 记录原始样本 | 同一变换下比较原始联合密度 | 把执行后的动作错当原始样本会改变比值 | 已采用 | [ElegantRL](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/elegantrl/agents/net.py#L271-L334) |
| S | 离散动作语义 | 传整数动作 | 分类分布的 log_prob 与所执行索引一致 | 可能把动作 1 错转成 0 | 已采用 | [PyTorch](https://docs.pytorch.org/docs/stable/distributions.html#categorical) |
| S | 数值检查 | 检查有限值与形状 | 对比新旧分布和样本数 | 先查溢出和下溢再调学习率 | 诊断批开启 | [分类分布](https://docs.pytorch.org/docs/stable/distributions.html#categorical) |
| S | 评估隔离 | 独立评估环境 | 冻结策略及归一化统计 | 泄漏会高估迁移。按训练种子聚合 | 已采用 | [SB3 指南](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) |
| A | GAE | γ 0.99，λ 0.95 | 减小长轨迹的估计噪声 | 过短的有效范围不利于延迟奖励 | 已采用 | [GAE 原文](https://arxiv.org/abs/1506.02438) |
| A | 优势标准化 | 先用整批 | 降低批次尺度变化 | 小批标准化另作对照，常数批无梯度信号 | 整批 | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| A | PPO-Clip | ε 0.2 | 限制代理目标对极端比值的激励 | 不能保证最终 KL 小，多轮更新后仍需检查 | 已采用 | [PPO 原文](https://arxiv.org/abs/1707.06347) |
| A | 打乱小批量 | 2048 条分 8 批，6 轮 | 提高数据利用率 | 对前馈网络适用。轮数过多增大策略偏移 | 已采用 | [ICLR 37 项](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| A | 分别建立策略与价值网络 | 各两层 128 | 降低两个目标相互干扰 | 像素任务独立卷积增加计算量 | 已采用 | [消融研究](https://arxiv.org/abs/2006.05990) |
| A | Adam 与数值稳定项 | LR 3e−4，ε 1e−8 | 按梯度二阶矩调步长 | Adam ε 与策略 clip 不同，另测 1e−5 | AdamEps | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| A | 梯度裁剪 | 分别裁至 0.5 | 抑制异常大梯度 | 分别裁剪和全局合并裁剪的阈值不同 | 已采用 | [SB3 PPO](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/ppo/ppo.py) |
| A | 训练诊断 | 每轮测 KL 与超界率 | 识别异常更新、过早确定和价值失配 | 诊断开销和早停对预算的影响分开 | 部分记录 | [ICLR 37 项](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| A | 种子配对 | 初筛 3，复核 5 | 保留每个独立模型 | 在同组种子上选优会高估增益，需新种子复核 | 已采用 | [评估研究](https://arxiv.org/abs/2108.13264) |
| A | 向量化采样 VecEnv | 支持 8×256 并保留 1×2048 基线 | 共享策略批量推理，多进程并行推进环境 | 工程上建议支持。收益和实际加速需分别验证 | 六任务独立配对实验 | [Gymnasium](https://gymnasium.farama.org/api/vector/async_vector_env/) |
| B | 观测标准化 | 混合量纲优先试 | 按维运行均值与方差，冻结评估统计 | 独热和天然有界输入不一定受益 | ObsRMS | [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml) |
| B | 观测裁剪 | 标准化后 ±10 | 限制极端状态输入 | 掩盖有意义的尾部状态，和归一化分开验证 | 与 ObsRMS 同开 | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| B | 奖励缩放 | 先看价值目标尺度 | 用折扣累计量的标准差缩放 | 评价仍须使用原始任务得分 | RewardRMS | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| B | 奖励裁剪 | 异常反馈或 Atari | 限制异常奖励影响 | 会改变不同得分的相对意义 | 与 RewardRMS 同开 | [CleanRL Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py) |
| B | 正交初始化 | 隐藏层增益 √2 | 控制层间传播尺度 | 输出增益与激活函数有交互 | Ortho | [ICLR 37 项](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| B | 策略输出层小增益 | 单测 0.01 | 让初始离散分布接近均匀 | 已有强先验时未必合适 | ActorHead | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| B | 激活函数 | ReLU 与 Tanh | 比较非负稀疏表征和有界表征 | 大输入会让 Tanh 饱和，区别于动作映射 | Tanh | [消融研究](https://arxiv.org/abs/2006.05990) |
| B | 学习率衰减 | 固定与线性衰减成对试 | 降低末期破坏已学行为的风险 | 太早降低步长可能停在次优点 | LinearLR | [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py) |
| B | 自适应学习率 | 目标 KL 0.01 起试 | 高维控制根据分布变化调步长 | 联合 KL 随动作维数变化。FreeRL 只调下一轮 Actor | AdaptiveKL | [rl_games](https://github.com/Denys88/rl_games/blob/master/rl_games/common/schedulers.py) |
| B | KL 早停 | 先只记录再试 | 已超过目标时提前结束本批优化 | 实际梯度步数不再固定 | 未开 | [SB3 PPO](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/ppo/ppo.py) |
| B | 动作探索尺度 | σ 1 与 0.5 | 连续控制改变初期动作覆盖 | 过低可能原地停留，过高易贴边 | Std05 与 LogStdM1 | [消融研究](https://arxiv.org/abs/2006.05990) |
| B | 熵奖励 | 0、0.001、0.01 | 离散任务增加早期探索 | 持续随机可能损害精细控制。联合熵随维数变化 | Walker 与 DistShift | [RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml) |
| B | 环境数与轨迹长度 | 固定每批总样本再改 N×T | 比较轨迹多样性与分段估值的影响 | 缩短轨迹也改变 GAE 截断。Walker V3 逐条采样 | V2 与 V3 | [ICLR 37 项](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| B | 价值损失裁剪 | 有复现需求时再开 | 限制相邻优化的价值变化 | 受目标尺度和回报缩放影响 | 未开 | [SB3 PPO](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) |
| B | 卷积与帧堆叠 | 像素优先 4 帧 | 建模局部结构和时间方向 | 计算成本改变。先固定分辨率 | P4 + CNN | [CleanRL Atari](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py) |
| B | 计数内奖 | 0.05 除以访问次数平方根 | 稀疏目标鼓励新颖访问 | 局部观测混叠，内奖与外奖分开统计 | Count 与 CountGlobal | [计数探索](https://arxiv.org/abs/1606.01868) |
| B | 动作掩码 | 明确不可用动作时使用 | 采样与优化用一致合法集 | 掩码不能使用未来信息 | 未开 | [动作掩码研究](https://arxiv.org/abs/2006.14171) |
| C | LSTM 与 RIDE | 先做表示和记忆的单因素对照 | 部分可观测与长程稀疏任务 | 改变训练序列和内奖，需逐项拆开 | 未测 | [MiniGrid 项目](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results) |
| C | RND | 额外预测网络 | 以预测误差驱动探索 | 不可预测噪声可能吸引策略 | 未测 | [RND 原文](https://arxiv.org/abs/1810.12894) |
| C | PopArt | 多任务价值尺度差异大时 | 更新目标统计并补偿输出层 | 简单缩放价值标签不等价 | 未测 | [PopArt](https://arxiv.org/abs/1602.07714) |
| C | Symlog 与分布式价值 | 大跨度价值目标 | 压缩值域并预测离散分布 | 引入新损失和解码，需独立验证 | 未测 | [DreamerV3](https://arxiv.org/abs/2301.04104) |
| C | SimNorm | 学习隐空间表征时 | 对潜在表征分组归一化 | 不替代原始状态按维标准化 | 未测 | [TD-MPC2](https://arxiv.org/abs/2310.16828) |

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

| 任务 | FreeRL 步数<br>与训练种子 | 公开实现或复跑 | P4 固定 30 | Trick 方案 · 固定 30 | 相比公开成绩<br>或同预算复跑 | 相比 P4<br>胜 / 平 / 负 | 最终推荐 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Humanoid | 999,424 步<br>n=3 · 候选 9 | [pdarl 论文 PPO](https://arxiv.org/pdf/2603.10199#page=32)<br>671.1 ± 79.1<br>100 万步 | 546.75 ± 96.44 | ObsRMS<br>**5,296.59 ± 56.81** | +4625.49 | +4749.84<br>3 / 0 / 0 | 优先试 ObsRMS |
| Humanoid | 999,424 步<br>n=5 · 候选 4 | [pdarl 论文 PPO](https://arxiv.org/pdf/2603.10199#page=32)<br>671.1 ± 79.1<br>100 万步 | 524.43 ± 74.73 | ObsRMS + AdaptiveKL<br>**4,191.31 ± 1,680.89** | +3520.21 | +3666.88<br>5 / 0 / 0 | 优先试 ObsRMS |
| Humanoid | 5,001,216 步<br>n=3 · 候选 14 | [SLM-Lab PPO](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_t0_trial_metrics_scalar.json)<br>2661.26<br>1000 万步 · MA | 668.58 ± 145.29 | ObsRMS + LR 4e−5<br>**7,359.86 ± 429.08** | +4698.60 | +6691.28<br>3 / 0 / 0 | ObsRMS 后对照两种学习率 |
| Humanoid | 5,001,216 步<br>n=5 · 候选 6 | [SLM-Lab PPO](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_t0_trial_metrics_scalar.json)<br>2661.26<br>1000 万步 · MA | 648.34 ± 128.89 | ObsRMS + AdaptiveKL<br>**7,573.68 ± 440.29** | +4912.42 | +6925.34<br>5 / 0 / 0 | ObsRMS 后对照两种学习率 |
| MultiRoom N6 | 3,000,320 步<br>n=3 · 候选 7 | [SB3 PPO · DMGT 论文](https://arxiv.org/pdf/2611.07934#page=9)<br>0.000 ± 0.000<br>200 万步 | 0.00000 ± 0.00000 | Count<br>**0.00611 ± 0.01058** | +0.00611 | +0.00611<br>1 / 2 / 0 | 先检查探索与记忆 |
| MultiRoom N6 | 3,000,320 步<br>n=5 · 候选 7 | [SB3 PPO · DMGT 论文](https://arxiv.org/pdf/2611.07934#page=9)<br>0.000 ± 0.000<br>200 万步 | 0.00000 ± 0.00000 | Count<br>**0.00367 ± 0.00820** | +0.00367 | +0.00367<br>1 / 4 / 0 | 先检查探索与记忆 |
| Seaquest | 5,001,216 步<br>n=3 · 候选 2 | [CleanRL JAX + EnvPool](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)<br>1240.30 ± 419.36<br>同名 W&B 记录 9,999,360 步 | 487.56 ± 124.61 | P4 + CNN<br>**912.67 ± 467.70** | -327.63 | +425.11<br>3 / 0 / 0 | 优先试 CNN |
| Seaquest | 5,001,216 步<br>n=5 · CNN 单列 | [CleanRL JAX + EnvPool](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)<br>1240.30 ± 419.36<br>同名 W&B 记录 9,999,360 步 | — | P4 + CNN<br>**785.60 ± 387.75** | -454.70 | — | 待补 MLP84 |
| Seaquest | 10,000,384 步<br>n=5 · CNN 单列 | [CleanRL JAX + EnvPool](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)<br>1240.30 ± 419.36<br>同名 W&B 记录 9,999,360 步 | — | P4 + CNN<br>**1,085.07 ± 300.18** | -155.23 | — | [查看延长训练](#sea-budget) |
| DistShift1 · 原图 | 501,760 步<br>n=5 · 候选 8 | [SB3 2.8.0 复跑](experiments/train_sb3_distshift.py)<br>0.5679 ± 0.5184<br>501,760 步 | 0.5607 ± 0.5119 | LinearLR<br>**0.5664 ± 0.5171** | -0.0014<br>1 / 1 / 3 | +0.0057<br>3 / 2 / 0 | 另留新地图验证 |
| DistShift2 · 迁移 | 501,760 步<br>n=5 · 候选 8 | [SB3 2.8.0 复跑](experiments/train_sb3_distshift.py)<br>0.3800 ± 0.5203<br>501,760 步 | 0.0000 ± 0.0000 | LinearLR<br>**0.3786 ± 0.5184** | -0.0014<br>1 / 2 / 2 | +0.3786<br>2 / 3 / 0 | 沿用源图选择 |
| LunarLander | 1,024,000 步<br>n=3 · 候选 10 | [SB3 社区模型](https://huggingface.co/newt886/lunar_landing/blob/main/README.md)<br>258.23 ± 17.85<br>1007616 步 | 220.12 ± 36.93 | ObsRMS<br>**264.63 ± 21.78** | +6.40 | +44.51<br>3 / 0 / 0 | 优先试 ObsRMS |
| LunarLander | 1,024,000 步<br>n=5 · 候选 2 | [SB3 社区模型](https://huggingface.co/newt886/lunar_landing/blob/main/README.md)<br>258.23 ± 17.85<br>1007616 步 | 230.99 ± 34.67 | ObsRMS<br>**259.38 ± 17.02** | +1.15 | +28.38<br>4 / 0 / 1 | 优先试 ObsRMS |
| BipedalWalker | 4,096,000 步<br>n=3 · 候选 11 | [SB3 模型卡](https://huggingface.co/sb3/ppo-BipedalWalker-v3)<br>288.30 ± 2.23<br>500 万步 | 286.12 ± 9.08 | VecEnv<br>**291.78 ± 15.84** | +3.48 | +5.66<br>2 / 0 / 1 | 保留 P4，参考五种子 |
| BipedalWalker | 4,096,000 步<br>n=5 · 候选 3 | [SB3 模型卡](https://huggingface.co/sb3/ppo-BipedalWalker-v3)<br>288.30 ± 2.23<br>500 万步 | 288.23 ± 7.39 | 无 | -0.07<br>用 P4 比较 | — | 保留 P4 |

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

### 参数对比　每次用多少样本、怎样更新

首行是六项任务共用的 [P4 设置](PPO2.py)。变体只改后文标出的项目。读公开成绩时，先看表中参数的依据。模型卡与发布配置对应特定模型或实验，脚本默认值只能说明复现起点。问号表示来源未明确或无法核对。

| 任务 | 实现与依据 | 环境数 × 采样步 | 小批量 × 轮数 | 学习率 | γ / λ | clip / 熵系数 |
| --- | --- | --- | --- | --- | --- | --- |
| 六项任务 | [P4](data/hyperparameters.csv) | 1 × 2048 | 256 × 6 | 3e−4 | 0.99 / 0.95 | 0.2 / 0 |
| 六项任务 | [P4 + VecEnv](#vecenv-results) | 8 × 256 | 256 × 6 | 3e−4 | 0.99 / 0.95 | 0.2 / 0 |
| LunarLander-v3 | [SB3 社区](https://huggingface.co/newt886/lunar_landing/blob/main/README.md)<br>模型卡 | ? × 1024 | 64 × 4 | ? | 0.999 / 0.98 | ? / 0.01 |
| BipedalWalker-v3 | [SB3](https://huggingface.co/sb3/ppo-BipedalWalker-v3)<br>模型卡 | 32 × 2048 | 64 × 10 | 3e−4 | 0.999 / 0.95 | 0.18 / 0 |
| Humanoid-v5 | [pdarl](https://arxiv.org/pdf/2603.10199#page=21)<br>论文表 3 | ? | 64 × ? | 3e−4 衰减 | 0.99 / 0.95 | 0.2 / 0 |
| Humanoid-v5 | [SLM-Lab](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_spec.json)<br>发布配置 | 16 × 2048 | 64 × 10 | 3e−4 | 0.99 / 0.95 | 0.2 / 0 |
| MultiRoom-N6 | [SB3 · DMGT 基线](https://arxiv.org/pdf/2611.07934#page=8)<br>论文 §5 与表 6 | ? | ? | SB3 默认 | ? / ? | ? / ? |
| MultiRoom-N6 | [PPO-LSTM](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/training/train.py)<br>训练入口默认 | 1 × 2048 | ? × 4 | 3e−4 | 0.99 / 0.95 | 0.2 / 0.01 |
| Seaquest-v5 | [CleanRL JAX](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py)<br>文档脚本与同名运行 | 8 × 128 | 256 × 4 | 2.5e−4 退火 | 0.99 / 0.95 | 0.1 / 0.01 |
| DistShift1 → 2 | [SB3 2.8.0](experiments/train_sb3_distshift.py)<br>本报告实测 | 1 × 2048 | 64 × 10 | 3e−4 | 0.99 / 0.95 | 0.2 / 0 |

MultiRoom 的[训练入口](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/training/train.py#L337-L352)传入 ppo_batch_size，默认值 64。[模型构造器](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/models/ppo_lstm.py#L321-L343)接收的却是 ppo_minibatch_size，默认每批 4 条序列。无法从这两个默认值确定公开基线实际批量。

### 实现对比　策略看见什么、如何选择动作

P4 的策略和价值网络各有两层 128 单元的 ReLU 隐层，用 Adam 优化。表中把相同训练预算下的变体和 P4 放在一起。Seaquest 的共同预算指 FreeRL 各训练种子分别采样 5,001,216 步，第三方沿用公开预算。

| 任务 | P4 每种子步数 | P4 输入与动作 | P4 变体的改动 | 公开实现的差异 |
| --- | --- | --- | --- | --- |
| LunarLander-v3 | 1,024,000 | 8 维状态，4 个离散动作 | ObsRMS 只改输入 | 社区 SB3 使用 MlpPolicy，未列层宽。只对一个模型做 20 回合确定性评估 |
| BipedalWalker-v3 | 4,096,000 | 24 维状态，4 维高斯动作经 tanh 执行 | ObsRMS 只改观测，RewardRMS 只改学习奖励 | SB3 用 MlpPolicy，并行采样 32 个环境。模型卡未列动作变换细节 |
| Humanoid-v5 | 5,001,216 | 348 维状态，17 维高斯动作经 tanh 执行 | 先加 ObsRMS，再分别比较固定小 LR 和 AdaptiveKL | pdarl 用 64/64 Tanh、价值系数 0.25。SLM-Lab 的策略与价值网络分开，用 Tanh、AdamW |
| MultiRoom-N6 | 3,000,320 | 984 维局部独热码和朝向，7 个动作 | Count 只增加访问内奖，策略仍看当前观测 | DMGT 论文的从零基线用 SB3 默认网络。另一个 PPO-LSTM 项目用 CNN + LSTM，入口默认隐层 256、序列上限 128 |
| Seaquest-v5 | 5,001,216 | 4 × 84 × 84 灰度帧展平，18 个动作 | [CNN84](components/seaquest_cnn.py) 用两套独立卷积，通道 16/32/32，保留 128/128 头 | CleanRL 的共享卷积通道为 32/64/64，再接 512 维共享层，最后分两头 |
| DistShift1 → 2 | 501,760 | 984 维局部独热码和朝向，7 个动作 | LinearLR 只改学习率日程 | [SB3 2.8.0](https://stable-baselines3.readthedocs.io/en/v2.8.0/modules/ppo.html) 用 64/64 Tanh。观测、预算、种子与冻结换图协议一致 |

### Trick 对比　哪些开关能单独解释差异

| 任务与检查项 | P4 | P4 加一项或组合 | 对应公开设置 |
| --- | --- | --- | --- |
| 六项任务 · 采样 | 单环境连续采 2,048 步 | [VecEnv](#vecenv-results) 用 8 个进程各采 256 步，各自计算 GAE，共用一套网络 | CleanRL JAX 的 Seaquest 配方使用 EnvPool，每批 8 × 128 步，编码器与预处理也不同 |
| LunarLander · 观测 | 原始状态 | ObsRMS | SB3 社区卡没有说明是否做观测归一化 |
| Walker · 归一化 | 观测、奖励都关闭 | 分别单开 ObsRMS 或 RewardRMS | SB3 模型卡列出 norm_obs=True、norm_reward=False。训练期的全部包装未核实 |
| Humanoid · 归一化 | 三项均关闭 | 只开 ObsRMS，价值目标仍用原尺度 | SLM-Lab 同时归一化观测、奖励与价值目标，还用正交初始化 |
| Humanoid · 策略 LR | 固定 3e−4 | 在 ObsRMS 上固定 4e−5，或从 3e−4 起按 KL 调节。价值 LR 均为 3e−4 | pdarl 用学习率衰减。SLM-Lab 列出 3e−4，未确认使用 KL 调节 |
| MultiRoom · 探索 | 仅外奖 | Count 加 0.05/√N，按回合清空访问次数 | SB3 从零基线无示范，PPO-LSTM 基线无内奖。后者的 [RIDE 和 Novelty](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results) 另改探索信号 |
| Seaquest · 输入与优化 | 像素除 255，整批标准化优势 | CNN84 保留两项设置 | CleanRL 同样除 255，按小批标准化优势，正交初始化并退火 LR |
| Seaquest · reward_clip | 关闭，保留原分 | CNN84 仍关闭 | 开启。对动作重复后的合计奖励取符号，+20 和 +100 都用 +1 学习，原始游戏分照常记录 |
| Seaquest · episodic_life | 掉命后若游戏继续，GAE 跨生命 | CNN84 仍按整局 | 开启。掉命处训练段结束，切断 GAE 和下一状态估值。整局分数可跨生命累计 |
| DistShift · 更新 | 固定 LR，整批标准化优势 | LinearLR 同步线性降低策略与价值 LR | SB3 复跑用固定 LR、正交初始化和小批优势标准化 |

例如，Seaquest 的两组 P4 只对照了编码器，无法从这组实验推断奖励裁剪或掉命切段的收益。两个开关分别改变奖励大小和回报传播边界，详见 [EnvPool 实现](https://github.com/sail-sg/envpool/blob/v0.6.4/envpool/atari/atari_env.h#L170-L224)、[整局计分](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L186-L222)和 [GAE](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py#L309-L328)。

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

| 任务与实现 | 成绩与来源 | 参数依据与训练设置 | 网络及处理 | 设备证据 | 分钟 |
| --- | --- | --- | --- | --- | --- |
| BipedalWalker-v3<br>SB3 模型卡 | [288.30 ± 2.23](https://huggingface.co/sb3/ppo-BipedalWalker-v3)<br>500 万步<br>发布模型的回合统计 | [模型卡](https://huggingface.co/sb3/ppo-BipedalWalker-v3)<br>32 × 2048，小批 64，10 轮，LR 3e−4，γ 0.999，λ 0.95，clip 0.18，熵 0 | MLP，向量环境。卡片列出 norm_obs=True、norm_reward=False，未推断训练期间全部包装 | 未核实 | 未核实 |
| BipedalWalker-v3<br>ElegantRL 931642e 示例日志 | [279.37 ± 1.30](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L240-L254)<br>79.7 万步<br>单环境函数后的末行 avgR 与 stdR，注释路径标为 VecPPO，不能确定实跑配方 | [相邻函数](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L203-L237)<br>1 × 4800，小批 512，repeat 32，LR 1e−4，γ 0.97，λ 0.93，clip 0.25，熵 0.02 | 2 个 worker，256/128/128，AdamW，有放回抽样，动作 tanh。保存名 VecPPO，配方与日志对应关系未确认 | 日志 ID 0，型号未列 | 14.28（857 秒） |
| BipedalWalker-v3<br>ElegantRL 931642e 示例日志 | [264.75 ± 74.00](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L300-L322)<br>77.4 万步<br>向量函数后的日志末行，非训练种子方差 | [相邻函数](https://github.com/AI4Finance-Foundation/ElegantRL/blob/931642e/examples/demo_A2C_PPO.py#L259-L295)<br>4 × 1600，小批 512，repeat 32，LR 2e−4，γ 0.98，λ 0.93，clip 0.25，熵 0.02 | 2 个 worker，256/128/128，AdamW，有放回抽样，动作 tanh。保存名 PPO，配方与日志对应关系未确认 | 日志 ID 0，型号未列 | 21.30（1,278 秒） |
| LunarLander-v3<br>SB3 社区模型 | [258.23 ± 17.85](https://huggingface.co/newt886/lunar_landing/blob/main/README.md)<br>1007616 步<br>单个模型确定性评估 20 回合，误差为回合 SD，非官方多种子基准 | [模型卡](https://huggingface.co/newt886/lunar_landing/blob/main/README.md)<br>每环境 1024，64×4，γ 0.999，λ 0.98，熵 0.01。环境数、LR 与 clip 未列 | MlpPolicy，20 回合确定性评估。模型卡未确认训练归一化设置 | CPU，型号未列 | 未核实 |
| LunarLander-v2<br>SB3 模型卡 | [233.56 ± 53.89](https://huggingface.co/sb3/ppo-LunarLander-v2)<br>100 万步<br>发布模型评估，版本与 FreeRL v3 不同 | [模型卡](https://huggingface.co/sb3/ppo-LunarLander-v2)<br>16×1024，64×4，γ 0.999，λ 0.98，熵 0.01。LR 与 clip 未列 | MlpPolicy，未开 VecNormalize。保留 v2 版本标签 | 未核实 | 未核实 |
| Humanoid-v5<br>pdarl 论文 PPO | [671.1 ± 79.1](https://arxiv.org/pdf/2603.10199#page=32)<br>100 万步<br>表 7。10 个种子每个取最后 5 个评估点平均。误差为 2 SEM | [论文表 3](https://arxiv.org/pdf/2603.10199#page=21)<br>小批 64，LR 3e−4 衰减，γ 0.99，λ 0.95，clip 0.2，熵 0 | 64/64 Tanh，价值系数 0.25，不裁价值，不用双裁剪，梯度上限 0.5。v5 硬件未单列 | 未核实 | 未核实 |
| Humanoid-v5<br>pdarl 论文 PPO | [941.5 ± 182.6](https://arxiv.org/pdf/2603.10199#page=32)<br>300 万步<br>表 7。与 100 万步同口径。FreeRL 在该点未保留同协议复评 | [论文表 3](https://arxiv.org/pdf/2603.10199#page=21)<br>小批 64，LR 3e−4 衰减，γ 0.99，λ 0.95，clip 0.2，熵 0 | 64/64 Tanh，价值系数 0.25，不裁价值，不用双裁剪，梯度上限 0.5。v5 硬件未单列 | 未核实 | 未核实 |
| Humanoid-v4<br>CleanRL PyTorch | [716.11 ± 49.08](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy)<br>100 万步默认<br>3 种子，官方 pr-424 表，版本不同 | [文档对应脚本](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)<br>1 × 2048，小批 64，10 轮，LR 3e−4，γ 0.99，λ 0.95，clip 0.2，熵 0 | Tanh MLP，动作裁边，观测与奖励标准化再裁剪，LR 退火，价值裁剪 | 文档命令指定 CPU | 未核实 |
| Seaquest-v5<br>CleanRL JAX + EnvPool | [1240.30 ± 419.36](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)<br>同名 W&B 记录 9,999,360 步<br>官方 3 种子表为训练曲线统计，未逐一匹配运行 ID | [文档脚本与同名运行](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_envpool_xla_jax.py)<br>8 × 128，小批 256，4 轮，LR 2.5e−4，γ 0.99，λ 0.95，clip 0.1，熵 0.01 | 共享 CNN，像素缩放，符号奖励，掉命切段，优势标准化，未裁剪的价值 MSE，LR 退火 | RTX 3060 Ti × 2 主机，仅 GPU 0 观测到负载（同名运行） | 平均 40 分 16 秒 / 种子 |
| Seaquest-v5<br>Baselines PPO2 CNN | [1518.33 ± 400.35](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_atari_envpool_xla_jaxpy)<br>表内未明示<br>CleanRL 同表第二列，种子数未单独核定 | [同库默认](https://github.com/openai/baselines/blob/master/baselines/ppo2/defaults.py)<br>每环境 128，小批 全批分 4 份，4 轮，LR 2.5e−4 退火，γ 0.99，λ 0.95，clip 0.1，熵 0.01 | CNN，优势标准化，价值裁剪。标准 Atari 包装可裁奖励并按生命切段，原表命令未核定 | 未核实 | 未核实 |
| SeaquestNoFrameskip-v4<br>SB3 模型卡 | [1782.00 ± 43.31](https://huggingface.co/sb3/ppo-SeaquestNoFrameskip-v4)<br>1000 万步<br>旧版环境包装和奖励口径不同 | [模型卡](https://huggingface.co/sb3/ppo-SeaquestNoFrameskip-v4)<br>8×128，256×4，LR 2.5e−4 和 clip 0.1 线性衰减，熵 0.01 | CnnPolicy，4 帧堆叠，NoFrameskip-v4 包装 | 未核实 | 未核实 |
| MultiRoom-N6<br>SB3 PPO · DMGT 论文 | [0.000 ± 0.000](https://arxiv.org/pdf/2611.07934#page=9)<br>200 万步<br>从零训练，5 个训练种子，误差按所有测试回合汇总 | [论文 §5 与表 6](https://arxiv.org/pdf/2611.07934#page=8)<br>SB3 默认网络及参数，版本与具体数值未列。5 个训练种子 | 普通 PPO 从零训练，无示范。固定测试回合选最可能动作。 | i7-12700H 或服务器 · 设备池 | 44–56 分钟（跨方法与种子） |
| MultiRoom-N6<br>公开探索项目 | [PPO-LSTM 0.00](https://github.com/Ruichu-Xia/minigrid-with-curiosity#results)<br>无内奖基线的预算未列明<br>同项目 RIDE 0.60、新颖性内奖 0.57。N6 约 300 万帧是新颖性首次解决量级 | [训练入口默认](https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/training/train.py)<br>采样 2048，入口批量写 64，模型接口不同，实际批量待核，4 轮，LR 3e−4，γ 0.99，λ 0.95，clip 0.2，熵 0.01 | 无内奖基线用 CNN + LSTM。入口默认隐层 256、序列上限 128。基线实际参数及设备未核实 | 未核实 | 未核实 |
| DistShift1 → 2<br>SB3 2.8.0 复跑 | [源 0.5679 ± 0.5184，迁移 0.3800 ± 0.5203](data/shift_pairs.csv)<br>501,760 步<br>五种子复跑。未核实同版本、同迁移协议的独立公开分数 | [本报告实测](experiments/train_sb3_distshift.py)<br>1 × 2048，小批 64，10 轮，LR 3e−4，γ 0.99，λ 0.95，clip 0.2，熵 0 | 64/64 Tanh，正交初始化，小批优势标准化，无价值裁剪，独热网格。五种子冻结迁移 | 275HX CPU 单线程 | 13.09 ± 0.09 |
| LunarLander-v3<br>SLM-Lab PPO | [183.30](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_lunar_arc_2026_02_11_201303/ppo_lunar_arc_t0_trial_metrics_scalar.json)<br>30 万<br>官方 benchmark 的 MA，最多 4 个 session，非冻结复评 | [发布配置](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_lunar_arc_2026_02_11_201303/ppo_lunar_arc_t0_spec.json)<br>8 × 512，小批 256，15 轮，LR Actor 5.65e−4 / Critic 5.58e−3，γ 0.9914，λ 0.9527，clip 0.236 → 0.2，熵 1e−5 | 分开 128/128 Tanh，双 AdamW，正交初始化，梯度上限 1，价值系数 1.1395 | gpu=auto，型号未列 | 未核实 |
| Humanoid-v5<br>SLM-Lab PPO | [2661.26](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_t0_trial_metrics_scalar.json)<br>1000 万<br>官方 trial 的 total_reward_ma，训练预算约为 P4 两倍 | [发布配置](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_mujoco_arc_humanoid_2026_02_12_185439/ppo_mujoco_arc_humanoid_spec.json)<br>16 × 2048，小批 64，10 轮，LR 3e−4，γ 0.99，λ 0.95，clip 0.2，熵 0 | 分开 Tanh，AdamW，观测、奖励和价值目标归一化，初始 log σ=0 | gpu=auto，型号未列 | 未核实 |
| Seaquest-v5<br>SLM-Lab PPO | [1775.14](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_atari_arc_seaquest_2026_02_11_095444/ppo_atari_arc_seaquest_t0_trial_metrics_scalar.json)<br>1000 万 max_frame<br>官方 benchmark 的 MA，帧计数与回报口径另见配方 | [发布配置](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_atari_arc_seaquest_2026_02_11_095444/ppo_atari_arc_seaquest_t0_spec.json)<br>16 × 128，小批 256，4 轮，LR 2.5e−4，γ 0.99，λ 0.95，clip 0.1，熵 0.01 | 共享 32/64/64 CNN，正交初始化，AdamW 线性退火，像素缩放，life_loss_info=true | gpu=auto，型号未列 | 未核实 |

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
| BipedalWalker-v3 | -7.79 | 3/5 | 配对差中位数 +2.99，种子间标准差 29.17 |

<a id="obs-walker"></a>

**Walker** 的 seed 0–4 分别为 -57.23、+7.35、+2.99、+16.95、-9.00 分。前三个种子的平均差为 -15.63，其中两个为正，seed 0 的降幅超过其余两者的增益之和。后两个种子的平均差为 +3.98，合计五个种子的平均差为 -7.79。

Humanoid 的 348 个输入分量混合姿态、速度、惯性与力，LunarLander 有连续状态和二值触地标记，Walker 同时提供关节、接触和测距信息。结果支持把量纲作为**安排消融顺序**的依据。要把差异归因到量纲本身，还需在同一个环境内只改变各通道单位并重复测量。

<a id="human-budget"></a>

### H2　调小更新幅度，收益主要出现在哪一段

**Humanoid 的早期优势取决于对照。** 保持 ObsRMS 开启，Actor 的原学习率为 3×10⁻⁴，固定小学习率为 4×10⁻⁵，AdaptiveKL 从原学习率起步再按 KL 调节。Critic 均为 3×10⁻⁴。第 488 次更新相当于 999,424 步，第 2,442 次为 5,001,216 步。下表只列两个时点都完成五种子固定复评的配置。

| 配置 | 第 488 次固定 30 | 第 2,442 次固定 30 | 最后 50 次 |
| --- | --- | --- | --- |
| P4 | 524.43 ± 74.73 | 648.34 ± 128.89 | 640.11 ± 125.15 |
| AdaptiveKL | 457.29 ± 55.50 | 698.74 ± 131.45 | 688.01 ± 130.29 |
| ObsRMS | 3,737.20 ± 2,153.15 | 3,651.38 ± 1,573.78 | 3,923.48 ± 1,444.54 |
| ObsRMS + AdaptiveKL | 4,191.31 ± 1,680.89 | 7,573.68 ± 440.29 | 7,630.34 ± 466.09 |
| ObsRMS + LR 4e−5 | 1,959.47 ± 1,576.40 | 7,411.35 ± 658.52 | 7,284.84 ± 515.12 |

| 在 ObsRMS 上改用 AdaptiveKL | 第 488 次 · 平均差 / 中位差 / 胜出 | 第 2,442 次 · 平均差 / 中位差 / 胜出 |
|---|---:|---:|
| 相对原学习率 | +454.11 / −518.30 / **2/5** | +3,922.30 / +4,177.39 / **5/5** |
| 相对固定小学习率 | +2,231.83 / +1,195.30 / **5/5** | +162.34 / −57.90 / **2/5** |

**换一组训练种子，在线趋势会反过来。** 以只开 ObsRMS 为例，分别看第 439–488 次和第 2,393–2,442 次更新后的 50 个在线回报。只看 seed 0–2，均值从 4,910.97 降到 3,423.33。加上 seed 3、4 后，五种子均值从 3,473.61 升到 3,923.48。同期五种子的固定 30 回合均值从 3,737.20 变为 3,651.38。前者反映一段训练中 50 份策略的表现，比较两份冻结权重时应看后者。

**约百万步时**，自适应只对这档固定小学习率表现出一致优势。对原学习率，seed 3、4 的大幅改善拉高了均值，另三个种子都下降。**约五百万步时**，固定小学习率和自适应都在五个种子上超过原学习率。两者之间配对差的样本 SD 为 865.81，难以排出稳定先后。固定小学习率参考了前三个种子的自适应轨迹，仍需用新的训练种子验证。

<details markdown="1">
<summary>逐种子看两个对照、ObsRMS 与 AdaptiveKL 的交互，以及单开 LinearLR 的效果</summary>

下表均取自适应组减去同一训练种子的对照组，三种方案都开 ObsRMS。

| 训练种子 | 488 · 对原 LR | 488 · 对小 LR | 2,442 · 对原 LR | 2,442 · 对小 LR |
| --- | --- | --- | --- | --- |
| 0 | -2,080.51 | +552.07 | +6,137.56 | -57.90 |
| 1 | -3,510.10 | +525.45 | +1,584.18 | -822.59 |
| 2 | -518.30 | +4,085.41 | +3,388.07 | +725.39 |
| 3 | +3,807.25 | +1,195.30 | +4,177.39 | -370.05 |
| 4 | +4,572.22 | +4,800.93 | +4,324.32 | +1,336.83 |
| 均值 | +454.11 | +2,231.83 | +3,922.30 | +162.34 |
| 中位数 | -518.30 | +1,195.30 | +4,177.39 | -57.90 |
| 正差 | 2/5 | 5/5 | 5/5 | 2/5 |

**开关 ObsRMS 会怎样改变 AdaptiveKL 的增益？** A = AdaptiveKL − P4，B = 两者同开 − ObsRMS。对同一个训练种子计算 B−A，正值表示开启 ObsRMS 后 AdaptiveKL 带来的增益更大。

| 训练种子 | 488 · A | 488 · B | 488 · B−A | 2,442 · A | 2,442 · B | 2,442 · B−A |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | +15.93 | -2,080.51 | -2,096.44 | +326.62 | +6,137.56 | +5,810.93 |
| 1 | -92.91 | -3,510.10 | -3,417.19 | -147.48 | +1,584.18 | +1,731.66 |
| 2 | -114.93 | -518.30 | -403.37 | +123.99 | +3,388.07 | +3,264.08 |
| 3 | -102.93 | +3,807.25 | +3,910.18 | +158.36 | +4,177.39 | +4,019.04 |
| 4 | -40.89 | +4,572.22 | +4,613.11 | -209.51 | +4,324.32 | +4,533.83 |
| 均值 | -67.15 | +454.11 | +521.26 | +50.40 | +3,922.30 | +3,871.91 |
| 中位数 | -92.91 | -518.30 | -403.37 | +123.99 | +4,177.39 | +4,019.04 |
| 正差 | 1/5 | 2/5 | 2/5 | 3/5 | 5/5 | 5/5 |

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

| 任务与步数 | 0–2 选出 | 0–2 平均差 | seed 3 差 | seed 4 差 | 3–4 平均差 |
| --- | --- | --- | --- | --- | --- |
| Humanoid<br>999,424 步 | ObsRMS<br>4 个候选 | +4,749.84 | +1,293.84 | +520.46 | +907.15 |
| Humanoid<br>5,001,216 步 | ObsRMS + LR 4e−5<br>6 个候选 | +6,691.28 | +7,793.98 | +5,947.22 | +6,870.60 |
| MultiRoom N6<br>3,000,320 步 | Count<br>7 个候选 | +0.01 | +0.00 | +0.00 | +0.00 |
| DistShift<br>501,760 步 | LinearLR<br>8 个候选 | +0.0024 | +0.0143 | +0.0071 | +0.0107 |
| DistShift<br>501,760 步 | Tanh<br>8 个候选 | +0.0024 | -0.9321 | +0.0000 | -0.4661 |
| LunarLander<br>1,024,000 步 | ObsRMS<br>2 个候选 | +44.51 | -21.40 | +29.78 | +4.19 |
| BipedalWalker<br>4,096,000 步 | VecEnv<br>3 个候选 | +5.66 | +0.00 | -59.89 | -29.94 |

例如，DistShift1 的 LinearLR 与 Tanh 在前三个种子并列第一。看后两个种子，与 P4 的平均差分别为 +0.0107 和 −0.4661。两种配置在第一次筛选时无法区分。LunarLander 的 ObsRMS 在前三个种子都超过 P4，追加种子却一负一正。

这张表回答的是**换训练种子之后，优于 P4 的方向能否保持**。只有一个候选时没有选优过程。各组已使用相同的 30 个评估种子，这也是对历史结果的回看。两个追加种子无法替代预先留出的独立测试集。[下载按训练种子拆分的差值](data/seed_review.csv)

</details>

### H4　像素输入相同，空间表示还能改变成绩吗

**在每种子 5,001,216 步的固定 30 回合复评中，P4 + CNN 在配对种子 0、1、2 上均高于 P4 · MLP84。** 平均值从 487.56 提到 912.67。逐种子增量为 +116.00、+913.33、+246.00，配对增量均值为 425.11，样本标准差为 427.78。seed 1 贡献了约 72% 的总增量。这 3 个配对种子中，CNN 与 MLP84 每种子平均训练用时分别为 513.1 分钟和 533.0 分钟，训练并发和诊断开销不同，用时仅供参考。

**共同预算只用于 FreeRL 内部比较。** 每个方案的每个训练种子各采样 5,001,216 个环境步。单环境 P4 · MLP84 和 P4 + CNN 每次采 2,048 步。[VecEnv](#vecenv-results) 沿用 MLP84，改为 8 个环境各采 256 步。CleanRL 的公开成绩按训练曲线统计，同名 W&B 运行每种子 9,999,360 步，单独列作参考。

上述三种网络的正式训练和 CNN 延长段均使用 CPU，每个进程设 1 个 PyTorch 计算线程。另做的 [GPU 短测](#speed-samples)只比较用时。

<details markdown="1">
<summary>看编码器对照的全程均值、末 50 和逐种子差异</summary>

以下三组都取到第 **2,442** 次更新，末 50 次包含该次。MLP42 与 MLP84 主要比较分辨率，MLP84 与 P4 + CNN 主要比较编码器。

| 模型 | 前三个种子的最近 50 次均值 | 跨种子均值 ± SD | 全程均值 ± SD |
| --- | --- | --- | --- |
| P4 · MLP84 | 514.8 / 738.0 / 343.2 | 532.00 ± 197.96 | 416.18 ± 82.94 |
| P4 + CNN | 708.0 / 1505.2 / 471.2 | 894.80 ± 541.72 | 645.74 ± 229.24 |
| P4 · MLP42 | 406.0 / 419.6 / 339.2 | 388.27 ± 43.03 | 332.61 ± 75.98 |

这里只改变编码器。要回答符号奖励和生命分段是否有效，还需要分别切换这两项。

</details>

<a id="sea-budget"></a>

#### 延长同一批 CNN 的预算

**数据截至 2026-12-16 16:49**　FreeRL 的 5 个 CNN 种子均记录到第 4,883 次更新，已完成目标预算复评 5/5。左图只比较配对种子 0–2，右图逐一展示 CNN 种子。

![Seaquest 同一批 CNN 从 500 万步延长到千万步的曲线](figures/seaquest_budget.png)

| seed | 累计更新 | 累计环境步 | 累计分钟 | 500 万固定 30 | 千万最后 | 千万末 50 | 千万固定 30 | 固定 30 差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4,883 | 10,000,384 | 1005.2 | 696.67 | 940.00 | 834.00 | 984.67 | 288.00 |
| 1 | 4,883 | 10,000,384 | 1041.2 | 1449.33 | 1580.00 | 1426.00 | 1474.67 | 25.33 |
| 2 | 4,883 | 10,000,384 | 1023.5 | 592.00 | 760.00 | 620.00 | 652.00 | 60.00 |
| 3 | 4,883 | 10,000,384 | 937.0 | 741.33 | 1000.00 | 1108.40 | 1175.33 | 434.00 |
| 4 | 4,883 | 10,000,384 | 932.4 | 448.67 | 1400.00 | 1132.80 | 1138.67 | 690.00 |
| 均值 ± SD | 4,883 | 10,000,384 | 987.85 ± 50.19 | 785.60 ± 387.75 | 1,136.00 ± 341.00 | 1,024.24 ± 308.17 | 1,085.07 ± 300.18 | 299.47 ± 275.34 |

同一批 5 个训练种子各增加 4,999,168 步后，固定 30 回合的跨种子均分从 **785.60** 变为 **1,085.07**，平均变化 **+299.47**。5/5 个种子提升，平均额外训练 504.2 分钟。只有 CNN 到达第二个预算，无法在此估计同预算下 CNN 与 MLP 的差。

虚线表示第 2,442 次更新完成。各模型保留权重、Adam、训练步数及 PyTorch 和全局 NumPy 随机状态。旧断点没有保存 ALE 游戏现场与环境随机状态，训练和在线评估从第 2,443 次更新起各自重新开局。折线表示同一组模型累计训练到千万步，无法逐帧复现一次连续运行的轨迹。MLP 没有同预算终点。[逐种子读数](data/seaquest_budget.csv) · [均值与方差](data/seaquest_budget_stats.csv)

<a id="room-eval"></a>

### H5　出现成功轨迹后，策略学会走六个房间了吗

| 方案 | 训练成功 · 采样动作 | 在线成功 · 已见地图 | 固定复评成功 · 另选 30 图 |
| --- | --- | --- | --- |
| P4 | 0/125,010 | 0/7,325 | 0/150 |
| Ortho | 0/125,010 | 0/7,325 | 0/150 |
| LinearLR | 0/125,010 | 0/7,325 | 0/150 |
| Tanh | 0/125,010 | 0/7,325 | 0/150 |
| AdaptiveKL | 0/125,010 | 0/7,325 | 0/150 |
| Count | 462/125,187 | 15/7,325 | 1/150 |
| CountGlobal | 318/125,101 | 2/7,325 | 0/150 |
| VecEnv | 0/125,000 | 0/7,325 | 0/150 |

**Count 在训练中成功 462 次，在线评估成功 15 次，换一批地图后最终策略成功 1/150 次。** 三列依次衡量训练时采样动作得到的成功、不同更新时点在已见地图上的确定性表现，以及最终策略在另选地图上的表现。三者都只统计到达目标的外部奖励。模型、动作选择和地图同时有变化，不能把三列之间的差距全部归因于换图。

单环境训练和在线评估从相同种子开始。第 0 次基线对应训练第 1 张图，第 1 次更新后的评估对应训练第 2 张图。每次更新采 2,048 步，每局至多 120 步，第一次更新前就走完了至少 17 局，训练始终走在评估前面。

[按配置重建地图序列](data/multiroom_resets.csv)后，每个训练种子的 1,465 个在线场景都与训练对应回合的地图、起点和朝向一致。这里核查的是七种单环境方案共享的 5 个种子序列。按每个种子最长的训练记录核对了 125,192 次重置，固定种子 91000–91029 对应的 30 张布局没有重合。此处依据[环境重置重建](report/verify_multiroom.py)，没有逐局保存原始地图。VecEnv 的第一个子环境与在线评估从相同种子开始，其余七个使用不同种子。上述重合核验不覆盖这八路训练地图。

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

| 配置 | 训练 seed | 原图固定 30 | 迁移固定 30 | 原图成功 | 迁移成功 | 学会后迁移 | 曾在线成功 | 曾成功后失效 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0,1,2,3,4 | 0.5607 ± 0.5119 | 0.0000 ± 0.0000 | 3/5 | 0/5 | 0/3 | 4/5 | 1/5 |
| Ortho | 0,1,2,3,4 | 0.3786 ± 0.5184 | 0.1907 ± 0.4265 | 2/5 | 1/5 | 1/2 | 4/5 | 2/5 |
| LinearLR | 0,1,2,3,4 | 0.5664 ± 0.5171 | 0.3786 ± 0.5184 | 3/5 | 2/5 | 2/3 | 3/5 | 0/5 |
| Tanh | 0,1,2,3,4 | 0.3757 ± 0.5145 | 0.0000 ± 0.0000 | 2/5 | 0/5 | 0/2 | 4/5 | 2/5 |
| AdaptiveKL | 0,1,2,3,4 | 0.3729 ± 0.5106 | 0.0000 ± 0.0000 | 2/5 | 0/5 | 0/2 | 3/5 | 1/5 |
| Count | 0,1,2,3,4 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0/5 | 0/5 | — | 1/5 | 1/5 |
| CountGlobal | 0,1,2,3,4 | 0.5607 ± 0.5119 | 0.0000 ± 0.0000 | 3/5 | 0/5 | 0/3 | 5/5 | 2/5 |
| 熵 0.01 | 0,1,2,3,4 | 0.3771 ± 0.5164 | 0.1893 ± 0.4233 | 2/5 | 1/5 | 1/2 | 3/5 | 1/5 |
| SB3 2.8.0 复跑 | 0,1,2,3,4 | 0.5679 ± 0.5184 | 0.3800 ± 0.5203 | 3/5 | 2/5 | 2/3 | 5/5 | 2/5 |
| VecEnv | 0,1,2,3,4 | 0.1879 ± 0.4201 | 0.0000 ± 0.0000 | 1/5 | 0/5 | 0/1 | 2/5 | 1/5 |

原图和迁移成功以固定复评回报大于 0 判定。学会后迁移的分母仅含最终权重在原图成功的模型，分母为 0 时留空。曾在线成功指训练过程中至少一次更新后确定性评估成功。曾成功后失效只计曾在线成功且最终原图失败的模型，分母为该组所有训练种子。

P4 在训练图学会 3/5，其中迁移成功 0/3。SB3 2.8.0 复跑 在训练图学会 3/5，其中迁移成功 2/3。八个 Trick 中，按学会原图的种子数计，LinearLR、CountGlobal 为 3/5。该指标只数成功，固定复评均值还受到成功路径长短影响。

从 50 份最终权重重新运行 3,000 个回合，逐个与保存的回报核对。同一模型在同一张图的 30 个种子上动作序列完全相同。这里每种配置的独立训练样本至多 5 个，即使算出 150 条回报也没有增加地图多样性。合并查看所有配置，原图成功的 21 份权重换图后有 6 份到达目标、15 份落入岩浆、0 份超时。[逐模型终止原因及动作序列](data/shift_replay.csv) · [复核脚本](report/verify_shift.py)

例如 P4 seed 0 的末 50 次均值为 0.8964，最后单次和冻结原图得分都为零。这样的模型先在原图失效，不能算作迁移失败的证据。这次只比较了一对固定布局，结论限于这两张图。[逐模型迁移、首次成功与退化](data/shift_pairs.csv) · [FreeRL 复现实验](experiments/train_distshift.py) · [SB3 对照实验](experiments/train_sb3_distshift.py)

</details>

<a id="vecenv-results"></a>

### 采样实现对照　八个环境能省多少时间，回报会变吗

**六项任务的平均用时都缩短了，固定复评没有一致提升。** 每轮都收集 2,048 步，P4 单环境连续采样，VecEnv 让 8 个环境进程各采 256 步，集中做批量推理。两者均用 CPU，打乱遍历 6 轮，每轮 8 个小批。轨迹长度、GAE 分段和采样并行度一起变化，不能把成绩变化单独归因于其中一项。

| 任务 | 用时 n | 分钟 / 种子 | 用时比 P4 ÷ VecEnv | 复评 n | 固定 30 回报 | 配对差 ± SD | 提高 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BipedalWalker | 3 | 46.2 → 24.4 | 1.89× | 5 | 288.2 → 279.7 | -8.6 ± 29.4 | 3/5 |
| Humanoid | 5 | 74.9 → 28.3 | 2.65× | 5 | 648.3 → 623.3 | -25.0 ± 152.5 | 2/5 |
| LunarLander | 5 | 8.3 → 3.9 | 2.12× | 5 | 231.0 → 206.9 | -24.1 ± 60.3 | 2/5 |
| DistShift | 5 | 8.7 → 3.3 | 2.62× | 5 | 0.561 → 0.188 | -0.373 ± 0.511 | 0/5 |
| MultiRoom N6 | 5 | 37.2 → 17.6 | 2.11× | 5 | 0.0 → 0.0 | +0.0 ± 0.0 | 0/5 |
| Seaquest | 3 | 533.0 → 402.9 | 1.32× | 3 | 487.6 → 525.8 | +38.2 ± 272.3 | 2/3 |

箭头从 P4 指向 VecEnv。用时比采用两组平均分钟数之比，包含在线评估，训练时的并发负载也会影响读数。差值为同种子 VecEnv 减 P4，SD 为配对差的样本标准差。Walker 的历史种子 3、4 只用于固定复评。MultiRoom 配对 0–4，Seaquest 配对 0–2，其他任务的固定复评配对 0–4。

![P4 与 VecEnv 按共同种子比较在线回报、用时和固定复评](figures/vecenv_paired.png)

- **对时间敏感时**，可以优先短测向量化采样。Humanoid 的平均训练用时从 74.9 降到 28.3 分钟，固定复评从 648.3 降到 623.3。这里只比较原始 P4，尚未验证与 ObsRMS 组合的成绩。
- **对最终成绩敏感时**，保留单环境对照。Walker 前三个种子平均提高 5.66 分，加入种子 3、4 后平均下降 8.58 分，主要受种子 4 下降 59.89 分影响。DistShift1 从 3/5 个训练种子成功降至 1/5。MultiRoom 的 5 个配对种子中，P4 和 VecEnv 的固定复评成功次数分别为 0/150 和 0/150。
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
| 稀疏长程探索 · MultiRoom-N6 | 分开记录首次成功、开门数和未见地图成功率，再测记忆与示范 | 只改优化器，或用内奖判断成功 | **公开实现支持** · [示范训练](#room-eval)有公开案例。**尚未验证** · FreeRL 的 Count 最终成功 1/150 次 |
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
| 先核验 | Seaquest 更换编码器的收益是否跨种子稳定 | 补单环境 P4 · MLP84 的 seed 3、4，各跑 5,001,216 步，与已完成的 CNN 同种子配对 | 共同步数与最终固定 30 的配对差、最差种子、分钟 |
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

| 任务 | n | P4 固定 30 | 所看配置 | 最后 | 末 50 | 固定 30 | 判断 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LunarLander | 5 | 230.99 ± 34.67 | ObsRMS | 277.93 ± 20.81 | 260.41 ± 19.62 | 259.38 ± 17.02 | 优先试标准化，单独保留未处理输入的对照 |
| BipedalWalker | 5 | 288.23 ± 7.39 | ObsRMS | 298.48 ± 4.38 | 288.78 ± 11.45 | 280.45 ± 35.35 | 对照[逐种子差值](#obs-walker)，分开看平均增益和胜出比例 |
| BipedalWalker | 5 | 288.23 ± 7.39 | RewardRMS | 228.42 ± 97.53 | 282.07 ± 23.02 | 277.67 ± 22.15 | 由 3 种子的微增变为 5 种子的下降，保留 P4 |
| Humanoid | 5 | 648.34 ± 128.89 | ObsRMS + AdaptiveKL | 7,719.26 ± 674.08 | 7,630.34 ± 466.09 | 7,573.68 ± 440.29 | 第 488 次相对固定小 LR 赢 5/5，相对原 LR 只赢 2/5。最终两种控步长方案都优于原 LR |
| Humanoid | 5 | 648.34 ± 128.89 | ObsRMS + LR 4e−5 | 7,468.09 ± 685.00 | 7,284.84 ± 515.12 | 7,411.35 ± 658.52 | 固定小学习率也有竞争力，值得保留 |
| MultiRoom N6 | 5 | 0.00000 ± 0.00000 | Count | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00367 ± 0.00820 | 另选 30 张地图，固定复评成功 1/150 次 |
| Seaquest | 3 | 487.56 ± 124.61 | P4 + CNN | 900.00 ± 629.60 | 894.80 ± 541.72 | 912.67 ± 467.70 | 与 MLP84 配对的 3 个种子均提高。CNN 全部种子的预算对照见[延长训练](#sea-budget) |
| DistShift | 5 | 0.561 ± 0.512 | LinearLR | 0.566 ± 0.517 | 0.566 ± 0.517 | 0.566 ± 0.517 | 训练图成功数相同，迁移图成功由 0/5 增至 2/5 |
| DistShift | 5 | 0.561 ± 0.512 | SB3 2.8.0 复跑 | 0.568 ± 0.518 | 0.563 ± 0.154 | 0.568 ± 0.518 | 独立复跑的公开实现。训练图 3/5，迁移图 2/5 |
| Walker 专题 | 5 | 288.23 ± 7.39 | P4 · 线性均值 + tanh | 251.36 ± 91.49 | 284.15 ± 9.17 | 288.23 ± 7.39 | 连续动作参数化对照，编号见第 4 章 |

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

### LunarLander-v3 · 500 次更新

每种子 1,024,000 个环境步。达标线为连续 50 次在线回报的均值 ≥ 200，从第 50 次更新开始检查。

![LunarLander 学习曲线](figures/curve_lunar.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 半数达标 | 达标数 | 达标者中位数 | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 5 | 256.91 ± 25.37 | 233.38 ± 30.23 | 230.99 ± 34.67 | 80.07 | 288 | 4/5 | 266 | 8.3 | — | — |
| ObsRMS | 5 | 277.93 ± 20.81 | 260.41 ± 19.62 | 259.38 ± 17.02 | 145.56 | 138 | 5/5 | 138 | 8.6 | P4 | +28.38 · 4/5 |
| RewardRMS | 3 | 277.89 ± 30.16 | 257.53 ± 26.90 | 247.48 ± 32.46 | 161.97 | 277 | 3/3 | 277 | 8.5 | P4 | +27.36 · 2/3 |
| Ortho | 3 | 147.12 ± 162.39 | 137.07 ± 74.42 | 146.50 ± 76.31 | -31.51 | 未达 | 1/3 | 408 | 7.4 | P4 | -73.62 · 1/3 |
| LinearLR | 3 | 216.36 ± 43.68 | 187.03 ± 33.55 | 185.34 ± 12.36 | 66.77 | 未达 | 1/3 | 426 | 7.3 | P4 | -34.77 · 1/3 |
| Tanh | 3 | 158.48 ± 57.07 | 98.97 ± 54.31 | 100.65 ± 74.07 | -75.68 | 未达 | 0/3 | — | 6.8 | P4 | -119.47 · 0/3 |
| ActorHead | 3 | 161.15 ± 146.76 | 139.06 ± 34.58 | 162.23 ± 37.97 | 32.61 | 未达 | 0/3 | — | 10.8 | P4 | -57.89 · 1/3 |
| AdamEps | 3 | 89.01 ± 156.41 | 151.74 ± 69.18 | 133.83 ± 94.91 | 54.00 | 未达 | 1/3 | 494 | 8.0 | P4 | -86.28 · 0/3 |
| AdaptiveKL | 3 | 153.44 ± 48.28 | 160.02 ± 18.38 | 164.53 ± 21.32 | 10.11 | 未达 | 0/3 | — | 8.8 | P4 | -55.59 · 0/3 |
| ObsRMS + AdaptiveKL | 3 | 50.28 ± 61.88 | 199.10 ± 7.37 | 188.61 ± 32.39 | 124.15 | 298 | 3/3 | 298 | 8.7 | ObsRMS | -76.02 · 0/3 |
| VecEnv | 5 | 230.03 ± 33.04 | 200.20 ± 44.46 | 206.85 ± 52.64 | 33.22 | 459 | 3/5 | 421 | 3.9 | P4 | -24.14 · 2/5 |

<details class="seed-detail" markdown="1">
<summary>展开 LunarLander 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 274.07 | 223.27 | 244.98 | 288.46 | 253.76 | 256.91 ± 25.37 | 643.4616 |
| ObsRMS | 298.07 | 253.16 | 278.27 | 261.30 | 298.85 | 277.93 ± 20.81 | 433.2255 |
| RewardRMS | 305.88 | 281.83 | 245.95 | — | — | 277.89 ± 30.16 | 909.5234 |
| Ortho | 232.04 | -40.12 | 249.45 | — | — | 147.12 ± 162.39 | 26370.2042 |
| LinearLR | 203.33 | 265.07 | 180.67 | — | — | 216.36 ± 43.68 | 1907.9763 |
| Tanh | 171.35 | 96.07 | 208.01 | — | — | 158.48 ± 57.07 | 3256.7124 |
| ActorHead | 243.82 | -8.29 | 247.93 | — | — | 161.15 ± 146.76 | 21538.1821 |
| AdamEps | 237.85 | -74.00 | 103.19 | — | — | 89.01 ± 156.41 | 24463.0733 |
| AdaptiveKL | 137.85 | 207.59 | 114.87 | — | — | 153.44 ± 48.28 | 2331.1779 |
| ObsRMS + AdaptiveKL | 33.07 | -1.16 | 118.95 | — | — | 50.28 ± 61.88 | 3828.9631 |
| VecEnv | 282.56 | 210.75 | 204.48 | 209.56 | 242.82 | 230.03 ± 33.04 | 1091.7087 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 235.83 | 249.21 | 183.61 | 263.73 | 234.51 | 233.38 ± 30.23 | 914.0777 |
| ObsRMS | 282.20 | 274.42 | 243.68 | 236.59 | 265.14 | 260.41 ± 19.62 | 385.1084 |
| RewardRMS | 278.19 | 227.12 | 267.29 | — | — | 257.53 ± 26.90 | 723.3683 |
| Ortho | 88.25 | 100.24 | 222.72 | — | — | 137.07 ± 74.42 | 5538.2022 |
| LinearLR | 162.85 | 225.34 | 172.91 | — | — | 187.03 ± 33.55 | 1125.6105 |
| Tanh | 158.19 | 51.50 | 87.21 | — | — | 98.97 ± 54.31 | 2949.8417 |
| ActorHead | 159.40 | 99.14 | 158.65 | — | — | 139.06 ± 34.58 | 1195.5615 |
| AdamEps | 205.41 | 176.14 | 73.66 | — | — | 151.74 ± 69.18 | 4786.4638 |
| AdaptiveKL | 161.75 | 177.47 | 140.84 | — | — | 160.02 ± 18.38 | 337.6433 |
| ObsRMS + AdaptiveKL | 193.49 | 196.35 | 207.45 | — | — | 199.10 ± 7.37 | 54.3519 |
| VecEnv | 254.31 | 214.05 | 145.70 | 164.10 | 222.83 | 200.20 ± 44.46 | 1976.2948 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 230.08 | 251.04 | 179.23 | 271.74 | 222.87 | 230.99 ± 34.67 | 1202.0042 |
| ObsRMS | 278.42 | 275.95 | 239.52 | 250.34 | 252.65 | 259.38 ± 17.02 | 289.6560 |
| RewardRMS | 274.74 | 211.58 | 256.13 | — | — | 247.48 ± 32.46 | 1053.3916 |
| Ortho | 151.15 | 67.97 | 220.37 | — | — | 146.50 ± 76.31 | 5823.0075 |
| LinearLR | 172.45 | 197.10 | 186.48 | — | — | 185.34 ± 12.36 | 152.8220 |
| Tanh | 186.09 | 61.14 | 54.71 | — | — | 100.65 ± 74.07 | 5485.8888 |
| ActorHead | 175.88 | 119.31 | 191.49 | — | — | 162.23 ± 37.97 | 1441.9888 |
| AdamEps | 218.42 | 151.90 | 31.19 | — | — | 133.83 ± 94.91 | 9008.5480 |
| AdaptiveKL | 158.90 | 188.09 | 146.59 | — | — | 164.53 ± 21.32 | 454.3312 |
| ObsRMS + AdaptiveKL | 193.66 | 218.18 | 154.00 | — | — | 188.61 ± 32.39 | 1049.0506 |
| VecEnv | 264.33 | 223.93 | 150.64 | 152.05 | 243.29 | 206.85 ± 52.64 | 2771.4106 |

</details>

### BipedalWalker-v3 · 2,000 次更新

每种子 4,096,000 个环境步。达标线为连续 50 次在线回报的均值 ≥ 250，从第 50 次更新开始检查。

[奖励缩放与五种子对照](#walker-result)。样本数不同时只在同种子交集上配对。

![BipedalWalker 学习曲线](figures/curve_walker.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 半数达标 | 达标数 | 达标者中位数 | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 5 | 295.17 ± 4.96 | 286.83 ± 8.21 | 288.23 ± 7.39 | 256.72 | 214 | 5/5 | 214 | 41.6 | — | — |
| ObsRMS | 5 | 298.48 ± 4.38 | 288.78 ± 11.45 | 280.45 ± 35.35 | 249.41 | 283 | 5/5 | 283 | 56.4 | P4 | -7.79 · 3/5 |
| RewardRMS | 5 | 228.42 ± 97.53 | 282.07 ± 23.02 | 277.67 ± 22.15 | 250.12 | 252 | 5/5 | 252 | 53.0 | P4 | -10.56 · 2/5 |
| Ortho | 3 | 290.45 ± 10.50 | 261.73 ± 22.71 | 265.45 ± 35.35 | 235.80 | 261 | 3/3 | 261 | 45.4 | P4 | -20.67 · 1/3 |
| LinearLR | 3 | 297.34 ± 8.77 | 189.55 ± 43.74 | 202.34 ± 115.61 | 223.08 | 276 | 3/3 | 276 | 44.5 | P4 | -83.78 · 1/3 |
| Tanh | 3 | 179.82 ± 174.56 | 271.25 ± 9.33 | 266.55 ± 13.82 | 211.80 | 481 | 3/3 | 481 | 39.1 | P4 | -19.56 · 0/3 |
| ActorHead | 3 | 290.08 ± 6.01 | 272.58 ± 27.75 | 285.77 ± 7.87 | 227.59 | 346 | 3/3 | 346 | 49.1 | P4 | -0.35 · 1/3 |
| AdamEps | 3 | 242.96 ± 82.76 | 251.97 ± 19.52 | 277.90 ± 6.16 | 234.69 | 290 | 3/3 | 290 | 48.2 | P4 | -8.22 · 1/3 |
| Std05 | 3 | 174.88 ± 106.62 | 171.40 ± 104.01 | 172.30 ± 110.33 | 131.97 | 未达 | 1/3 | 533 | 62.0 | P4 | -113.82 · 1/3 |
| LogStdM1 | 3 | 119.09 ± 30.68 | 116.86 ± 35.59 | 116.99 ± 34.96 | 89.12 | 未达 | 0/3 | — | 65.7 | P4 | -169.12 · 0/3 |
| AdaptiveKL | 3 | 298.36 ± 2.88 | 257.47 ± 57.00 | 269.81 ± 32.74 | 237.57 | 257 | 3/3 | 257 | 55.5 | P4 | -16.31 · 1/3 |
| VecEnv | 5 | 300.56 ± 7.02 | 292.86 ± 18.29 | 279.65 ± 27.57 | 247.99 | 359 | 5/5 | 359 | 25.1 | P4 | -8.58 · 3/5 |

<details class="seed-detail" markdown="1">
<summary>展开 BipedalWalker 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 289.91 | 294.12 | 302.29 | 291.73 | 297.81 | 295.17 ± 4.96 | 24.5863 |
| ObsRMS | 300.34 | 300.61 | 292.20 | 303.27 | 295.97 | 298.48 ± 4.38 | 19.1488 |
| RewardRMS | 296.05 | 112.87 | 309.30 | 131.21 | 292.66 | 228.42 ± 97.53 | 9511.3640 |
| Ortho | 283.40 | 285.45 | 302.52 | — | — | 290.45 ± 10.50 | 110.2737 |
| LinearLR | 300.86 | 303.81 | 287.37 | — | — | 297.34 ± 8.77 | 76.8742 |
| Tanh | 279.58 | -21.74 | 281.62 | — | — | 179.82 ± 174.56 | 30472.5215 |
| ActorHead | 294.75 | 292.20 | 283.30 | — | — | 290.08 ± 6.01 | 36.1043 |
| AdamEps | 147.79 | 282.99 | 298.10 | — | — | 242.96 ± 82.76 | 6849.9894 |
| Std05 | 117.30 | 109.43 | 297.91 | — | — | 174.88 ± 106.62 | 11367.6002 |
| LogStdM1 | 83.85 | 139.90 | 133.51 | — | — | 119.09 ± 30.68 | 941.4457 |
| AdaptiveKL | 295.07 | 299.57 | 300.43 | — | — | 298.36 ± 2.88 | 8.2800 |
| VecEnv | 304.42 | 307.05 | 304.12 | 297.50 | 289.69 | 300.56 ± 7.02 | 49.2879 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 274.91 | 284.50 | 296.93 | 286.48 | 291.30 | 286.83 ± 8.21 | 67.3951 |
| ObsRMS | 284.93 | 295.31 | 271.00 | 300.65 | 292.01 | 288.78 ± 11.45 | 131.1765 |
| RewardRMS | 290.52 | 243.33 | 303.65 | 281.75 | 291.11 | 282.07 ± 23.02 | 529.9808 |
| Ortho | 280.41 | 268.33 | 236.45 | — | — | 261.73 ± 22.71 | 515.8754 |
| LinearLR | 221.00 | 139.60 | 208.03 | — | — | 189.55 ± 43.74 | 1912.8683 |
| Tanh | 274.07 | 260.84 | 278.84 | — | — | 271.25 ± 9.33 | 87.0007 |
| ActorHead | 291.09 | 285.97 | 240.67 | — | — | 272.58 ± 27.75 | 770.2238 |
| AdamEps | 269.10 | 256.11 | 230.71 | — | — | 251.97 ± 19.52 | 381.1524 |
| Std05 | 122.78 | 100.59 | 290.82 | — | — | 171.40 ± 104.01 | 10818.7774 |
| LogStdM1 | 76.92 | 145.20 | 128.47 | — | — | 116.86 ± 35.59 | 1266.4760 |
| AdaptiveKL | 296.91 | 283.39 | 192.12 | — | — | 257.47 ± 57.00 | 3249.1091 |
| VecEnv | 301.52 | 304.73 | 303.52 | 293.40 | 261.12 | 292.86 ± 18.29 | 334.3468 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 275.92 | 293.33 | 289.10 | 288.25 | 294.57 | 288.23 ± 7.39 | 54.6538 |
| ObsRMS | 218.69 | 300.68 | 292.09 | 305.20 | 285.57 | 280.45 ± 35.35 | 1249.5242 |
| RewardRMS | 296.52 | 261.74 | 303.67 | 251.80 | 274.62 | 277.67 ± 22.15 | 490.8070 |
| Ortho | 284.63 | 287.06 | 224.66 | — | — | 265.45 ± 35.35 | 1249.4796 |
| LinearLR | 301.66 | 75.44 | 229.92 | — | — | 202.34 ± 115.61 | 13364.8325 |
| Tanh | 272.40 | 276.49 | 250.77 | — | — | 266.55 ± 13.82 | 191.0072 |
| ActorHead | 287.78 | 292.44 | 277.09 | — | — | 285.77 ± 7.87 | 61.9541 |
| AdamEps | 284.57 | 276.66 | 272.45 | — | — | 277.90 ± 6.16 | 37.8908 |
| Std05 | 116.00 | 101.47 | 299.42 | — | — | 172.30 ± 110.33 | 12173.2063 |
| LogStdM1 | 76.89 | 141.03 | 133.06 | — | — | 116.99 ± 34.96 | 1222.2364 |
| AdaptiveKL | 297.34 | 278.46 | 233.61 | — | — | 269.81 ± 32.74 | 1071.6984 |
| VecEnv | 273.74 | 298.18 | 303.42 | 288.25 | 234.68 | 279.65 ± 27.57 | 759.8475 |

</details>

### Humanoid-v5 · 2,442 次更新

每种子 5,001,216 个环境步。达标线为连续 50 次在线回报的均值 ≥ 5,000，从第 50 次更新开始检查。

![Humanoid 学习曲线](figures/curve_human.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 半数达标 | 达标数 | 达标者中位数 | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 5 | 764.91 ± 204.00 | 640.11 ± 125.15 | 648.34 ± 128.89 | 586.38 | 未达 | 0/5 | — | 74.9 | — | — |
| ObsRMS | 5 | 2,683.30 ± 2,652.86 | 3,923.48 ± 1,444.54 | 3,651.38 ± 1,573.78 | 3865.87 | 511 | 4/5 | 469 | 90.4 | P4 | +3003.04 · 5/5 |
| RewardRMS | 3 | 1,120.71 ± 836.72 | 999.61 ± 683.99 | 840.39 ± 430.62 | 714.70 | 未达 | 0/3 | — | 74.0 | P4 | +171.82 · 2/3 |
| Ortho | 3 | 484.75 ± 224.47 | 526.53 ± 51.80 | 509.35 ± 40.28 | 487.03 | 未达 | 0/3 | — | 64.2 | P4 | -159.23 · 0/3 |
| LinearLR | 5 | 1,735.21 ± 2,163.95 | 1,442.14 ± 1,660.65 | 1,409.40 ± 1,544.57 | 826.76 | 未达 | 0/5 | — | 71.8 | P4 | +761.06 · 4/5 |
| Tanh | 3 | 524.86 ± 194.99 | 640.11 ± 28.98 | 677.51 ± 42.35 | 566.37 | 未达 | 0/3 | — | 61.3 | P4 | +8.93 · 2/3 |
| ActorHead | 3 | 605.03 ± 39.28 | 526.71 ± 45.71 | 529.69 ± 41.21 | 533.39 | 未达 | 0/3 | — | 71.5 | P4 | -138.88 · 1/3 |
| AdamEps | 3 | 658.08 ± 219.99 | 611.11 ± 30.13 | 608.87 ± 23.50 | 560.11 | 未达 | 0/3 | — | 68.9 | P4 | -59.70 · 2/3 |
| Std05 | 3 | 598.49 ± 167.02 | 557.70 ± 67.87 | 566.73 ± 67.69 | 530.29 | 未达 | 0/3 | — | 83.1 | P4 | -101.84 · 0/3 |
| LogStdM1 | 3 | 579.84 ± 95.63 | 570.68 ± 92.50 | 592.71 ± 84.71 | 551.18 | 未达 | 0/3 | — | 81.0 | P4 | -75.86 · 1/3 |
| AdaptiveKL | 5 | 704.59 ± 126.41 | 688.01 ± 130.29 | 698.74 ± 131.45 | 562.19 | 未达 | 0/5 | — | 80.9 | P4 | +50.40 · 3/5 |
| ObsRMS + AdaptiveKL | 5 | 7,719.26 ± 674.08 | 7,630.34 ± 466.09 | 7,573.68 ± 440.29 | 5474.41 | 525 | 5/5 | 525 | 106.7 | ObsRMS | +3922.30 · 5/5 |
| ObsRMS + LR 4e−5 | 5 | 7,468.09 ± 685.00 | 7,284.84 ± 515.12 | 7,411.35 ± 658.52 | 4725.20 | 788 | 5/5 | 788 | 111.7 | ObsRMS | +3759.97 · 5/5 |
| ObsRMS + Std05 | 3 | 2,808.25 ± 3,542.46 | 4,221.40 ± 2,874.79 | 3,720.84 ± 2,477.43 | 3116.87 | 331 | 2/3 | 314.5 | 95.8 | ObsRMS | +115.96 · 1/3 |
| VecEnv | 5 | 635.51 ± 87.41 | 632.62 ± 103.55 | 623.30 ± 121.66 | 583.61 | 未达 | 0/5 | — | 28.3 | P4 | -25.04 · 2/5 |

<details class="seed-detail" markdown="1">
<summary>展开 Humanoid 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 641.58 | 775.85 | 769.40 | 549.31 | 1088.39 | 764.91 ± 204.00 | 41616.8611 |
| ObsRMS | 949.97 | 3406.39 | 358.64 | 6964.04 | 1737.45 | 2,683.30 ± 2,652.86 | 7037671.3440 |
| RewardRMS | 706.81 | 2083.70 | 571.60 | — | — | 1,120.71 ± 836.72 | 700093.2277 |
| Ortho | 742.81 | 334.76 | 376.68 | — | — | 484.75 ± 224.47 | 50384.7305 |
| LinearLR | 590.13 | 5593.09 | 809.17 | 1044.91 | 638.74 | 1,735.21 ± 2,163.95 | 4682684.1916 |
| Tanh | 727.13 | 338.06 | 509.39 | — | — | 524.86 ± 194.99 | 38022.9332 |
| ActorHead | 622.25 | 632.76 | 560.08 | — | — | 605.03 ± 39.28 | 1542.9862 |
| AdamEps | 635.49 | 450.25 | 888.49 | — | — | 658.08 ± 219.99 | 48395.3279 |
| Std05 | 475.16 | 788.56 | 531.75 | — | — | 598.49 ± 167.02 | 27896.9872 |
| LogStdM1 | 470.57 | 648.26 | 620.70 | — | — | 579.84 ± 95.63 | 9145.3212 |
| AdaptiveKL | 667.95 | 793.53 | 820.60 | 736.71 | 504.15 | 704.59 ± 126.41 | 15979.5222 |
| ObsRMS + AdaptiveKL | 7486.33 | 6963.36 | 7468.62 | 7914.21 | 8763.79 | 7,719.26 ± 674.08 | 454377.9323 |
| ObsRMS + LR 4e−5 | 7415.93 | 7818.35 | 7023.04 | 8419.82 | 6663.34 | 7,468.09 ± 685.00 | 469218.4483 |
| ObsRMS + Std05 | 903.09 | 6895.60 | 626.07 | — | — | 2,808.25 ± 3,542.46 | 12548992.6563 |
| VecEnv | 757.47 | 670.60 | 518.76 | 612.49 | 618.25 | 635.51 ± 87.41 | 7640.8504 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 510.35 | 831.15 | 670.93 | 548.63 | 639.48 | 640.11 ± 125.15 | 15663.7151 |
| ObsRMS | 3018.99 | 4643.33 | 2607.68 | 6114.79 | 3232.60 | 3,923.48 ± 1,444.54 | 2086691.8881 |
| RewardRMS | 587.17 | 1789.15 | 622.51 | — | — | 999.61 ± 683.99 | 467839.4729 |
| Ortho | 507.16 | 487.21 | 585.22 | — | — | 526.53 ± 51.80 | 2682.8947 |
| LinearLR | 665.91 | 4405.53 | 638.14 | 898.52 | 602.58 | 1,442.14 ± 1,660.65 | 2757744.5733 |
| Tanh | 653.86 | 659.65 | 606.81 | — | — | 640.11 ± 28.98 | 839.7804 |
| ActorHead | 556.22 | 549.84 | 474.06 | — | — | 526.71 ± 45.71 | 2089.0924 |
| AdamEps | 640.27 | 580.09 | 612.97 | — | — | 611.11 ± 30.13 | 907.9143 |
| Std05 | 490.56 | 626.27 | 556.27 | — | — | 557.70 ± 67.87 | 4605.9455 |
| LogStdM1 | 468.88 | 593.58 | 649.59 | — | — | 570.68 ± 92.50 | 8556.7611 |
| AdaptiveKL | 848.95 | 639.34 | 787.12 | 643.44 | 521.20 | 688.01 ± 130.29 | 16976.5694 |
| ObsRMS + AdaptiveKL | 7455.51 | 6959.41 | 7646.26 | 7897.45 | 8193.06 | 7,630.34 ± 466.09 | 217240.7239 |
| ObsRMS + LR 4e−5 | 7272.61 | 7814.87 | 6910.64 | 7774.27 | 6651.79 | 7,284.84 ± 515.12 | 265351.7163 |
| ObsRMS + Std05 | 905.78 | 6018.53 | 5739.90 | — | — | 4,221.40 ± 2,874.79 | 8264421.4588 |
| VecEnv | 652.47 | 718.26 | 503.85 | 739.93 | 548.57 | 632.62 ± 103.55 | 10722.5075 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 544.23 | 828.29 | 633.21 | 515.12 | 720.85 | 648.34 ± 128.89 | 16613.7835 |
| ObsRMS | 1118.78 | 5403.15 | 4292.73 | 3761.66 | 3680.59 | 3,651.38 ± 1,573.78 | 2476780.2966 |
| RewardRMS | 610.09 | 1337.20 | 573.90 | — | — | 840.39 ± 430.62 | 185435.4350 |
| Ortho | 487.46 | 484.75 | 555.84 | — | — | 509.35 ± 40.28 | 1622.6431 |
| LinearLR | 644.42 | 4161.92 | 686.06 | 948.99 | 605.62 | 1,409.40 ± 1,544.57 | 2385708.9048 |
| Tanh | 720.77 | 675.64 | 636.12 | — | — | 677.51 ± 42.35 | 1793.8495 |
| ActorHead | 576.64 | 512.99 | 499.46 | — | — | 529.69 ± 41.21 | 1698.4488 |
| AdamEps | 601.49 | 589.95 | 635.18 | — | — | 608.87 ± 23.50 | 552.1534 |
| Std05 | 498.06 | 633.39 | 568.75 | — | — | 566.73 ± 67.69 | 4581.3468 |
| LogStdM1 | 496.46 | 625.76 | 655.92 | — | — | 592.71 ± 84.71 | 7176.0672 |
| AdaptiveKL | 870.85 | 680.81 | 757.20 | 673.47 | 511.34 | 698.74 ± 131.45 | 17279.4741 |
| ObsRMS + AdaptiveKL | 7256.34 | 6987.34 | 7680.80 | 7939.05 | 8004.90 | 7,573.68 ± 440.29 | 193856.2199 |
| ObsRMS + LR 4e−5 | 7314.24 | 7809.93 | 6955.40 | 8309.10 | 6668.08 | 7,411.35 ± 658.52 | 433647.5233 |
| ObsRMS + Std05 | 868.13 | 5332.03 | 4962.38 | — | — | 3,720.84 ± 2,477.43 | 6137647.8687 |
| VecEnv | 546.70 | 767.11 | 496.22 | 738.99 | 567.46 | 623.30 ± 121.66 | 14800.3745 |

</details>

### MiniGrid-MultiRoom-N6-v0 · 1,465 次更新

每种子 3,000,320 个环境步。成功以外部回报大于零判定。

在线曲线对应已见地图。换一批地图的成绩见固定 30 和[地图重合核验](#room-eval)。

![MultiRoom N6 学习曲线](figures/curve_grid.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 37.2 | — | — |
| Ortho | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 36.7 | P4 | +0.00000 · 0/5 |
| LinearLR | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 36.0 | P4 | +0.00000 · 0/5 |
| Tanh | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 32.3 | P4 | +0.00000 · 0/5 |
| AdaptiveKL | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 41.3 | P4 | +0.00000 · 0/5 |
| Count | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00367 ± 0.00820 | 0.00123 | 36.1 | P4 | +0.00367 · 1/5 |
| CountGlobal | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00016 | 41.9 | Count | -0.00367 · 0/5 |
| VecEnv | 5 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 ± 0.00000 | 0.00000 | 17.6 | P4 | +0.00000 · 0/5 |

<details class="seed-detail" markdown="1">
<summary>展开 MultiRoom N6 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Ortho | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| LinearLR | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Tanh | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| AdaptiveKL | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Count | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| CountGlobal | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| VecEnv | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Ortho | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| LinearLR | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Tanh | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| AdaptiveKL | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Count | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| CountGlobal | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| VecEnv | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Ortho | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| LinearLR | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Tanh | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| AdaptiveKL | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| Count | 0.00000 | 0.01833 | 0.00000 | 0.00000 | 0.00000 | 0.00367 ± 0.00820 | 0.0000672222 |
| CountGlobal | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |
| VecEnv | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 ± 0.00000 | 0.0000000000 |

</details>

### ALE/Seaquest-v5 · 2,442 次更新

每种子 5,001,216 个环境步。达标线为连续 50 次在线回报的均值 ≥ 500，从第 50 次更新开始检查。

此表中 FreeRL 每个种子各训练 5,001,216 步。与单环境 P4 · MLP84 配对时只取共同种子 0–2。[同一批 CNN 种子的千万步进度](#sea-budget)另列。

![Seaquest 学习曲线](figures/curve_sea.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 半数达标 | 达标数 | 达标者中位数 | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 · MLP84 | 3 | 493.33 ± 277.37 | 532.00 ± 197.96 | 487.56 ± 124.61 | 416.18 | 1058 | 2/3 | 942.5 | 533.0 | — | — |
| P4 + CNN | 5 | 836.00 ± 455.72 | 761.36 ± 429.15 | 785.60 ± 387.75 | 597.10 | 536 | 5/5 | 536 | 483.7 | P4 · MLP84 | +425.11 · 3/3 |
| P4 · MLP42 | 3 | 413.33 ± 234.38 | 388.27 ± 43.03 | 465.56 ± 150.57 | 332.61 | 2078 | 3/3 | 2078 | 173.5 | P4 · MLP84 | -22.00 · 1/3 |
| VecEnv · MLP84 | 5 | 504.00 ± 221.54 | 493.52 ± 184.66 | 550.80 ± 192.66 | 372.18 | 1337 | 5/5 | 1337 | 389.0 | P4 · MLP84 | +38.22 · 2/3 |

<details class="seed-detail" markdown="1">
<summary>展开 Seaquest 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 · MLP84 | 420.00 | 800.00 | 260.00 | — | — | 493.33 ± 277.37 | 76933.3333 |
| P4 + CNN | 720.00 | 1600.00 | 380.00 | 800.00 | 680.00 | 836.00 ± 455.72 | 207680.0000 |
| P4 · MLP42 | 240.00 | 320.00 | 680.00 | — | — | 413.33 ± 234.38 | 54933.3333 |
| VecEnv · MLP84 | 800.00 | 180.00 | 480.00 | 560.00 | 500.00 | 504.00 ± 221.54 | 49080.0000 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 · MLP84 | 514.80 | 738.00 | 343.20 | — | — | 532.00 ± 197.96 | 39188.6400 |
| P4 + CNN | 708.00 | 1505.20 | 471.20 | 651.20 | 471.20 | 761.36 ± 429.15 | 184166.5280 |
| P4 · MLP42 | 406.00 | 419.60 | 339.20 | — | — | 388.27 ± 43.03 | 1851.8933 |
| VecEnv · MLP84 | 744.80 | 241.20 | 490.40 | 426.40 | 564.80 | 493.52 ± 184.66 | 34100.6720 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 · MLP84 | 580.67 | 536.00 | 346.00 | — | — | 487.56 ± 124.61 | 15527.2593 |
| P4 + CNN | 696.67 | 1449.33 | 592.00 | 741.33 | 448.67 | 785.60 ± 387.75 | 150353.9111 |
| P4 · MLP42 | 353.33 | 406.67 | 636.67 | — | — | 465.56 ± 150.57 | 22670.3704 |
| VecEnv · MLP84 | 796.00 | 260.67 | 520.67 | 573.33 | 603.33 | 550.80 ± 192.66 | 37118.9778 |

</details>

### MiniGrid-DistShift1-v0 · 245 次更新

每种子 501,760 个环境步。成功以外部回报大于零判定。

本节曲线使用 DistShift1。第二张地图的[冻结迁移结果](#shift-pairs)单独列出。SB3 复跑保留其默认网络与优化设置。

![DistShift 学习曲线](figures/curve_shift.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 5 | 0.561 ± 0.512 | 0.729 ± 0.408 | 0.561 ± 0.512 | 0.550 | 8.7 | — | — |
| Ortho | 5 | 0.379 ± 0.518 | 0.417 ± 0.353 | 0.379 ± 0.518 | 0.387 | 9.0 | P4 | -0.182 · 2/5 |
| LinearLR | 5 | 0.566 ± 0.517 | 0.566 ± 0.517 | 0.566 ± 0.517 | 0.495 | 8.8 | P4 | +0.006 · 3/5 |
| Tanh | 5 | 0.376 ± 0.514 | 0.581 ± 0.389 | 0.376 ± 0.514 | 0.447 | 8.7 | P4 | -0.185 · 1/5 |
| AdaptiveKL | 5 | 0.373 ± 0.511 | 0.154 ± 0.314 | 0.373 ± 0.511 | 0.193 | 8.7 | P4 | -0.188 · 0/5 |
| Count | 5 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.002 | 8.4 | P4 | -0.561 · 0/5 |
| CountGlobal | 5 | 0.561 ± 0.512 | 0.536 ± 0.491 | 0.561 ± 0.512 | 0.496 | 8.4 | Count | +0.561 · 3/5 |
| 熵 0.01 | 5 | 0.377 ± 0.516 | 0.267 ± 0.371 | 0.377 ± 0.516 | 0.350 | 8.3 | P4 | -0.184 · 1/5 |
| SB3 2.8.0 复跑 | 5 | 0.568 ± 0.518 | 0.563 ± 0.154 | 0.568 ± 0.518 | 0.600 | 13.1 | P4 | +0.007 · 3/5 |
| VecEnv | 5 | 0.188 ± 0.420 | 0.188 ± 0.420 | 0.188 ± 0.420 | 0.202 | 3.3 | P4 | -0.373 · 0/5 |

<details class="seed-detail" markdown="1">
<summary>展开 DistShift 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.000 | 0.932 | 0.000 | 0.932 | 0.939 | 0.561 ± 0.512 | 0.262009 |
| Ortho | 0.000 | 0.000 | 0.000 | 0.939 | 0.954 | 0.379 ± 0.518 | 0.268744 |
| LinearLR | 0.000 | 0.939 | 0.000 | 0.946 | 0.946 | 0.566 ± 0.517 | 0.267376 |
| Tanh | 0.000 | 0.939 | 0.000 | 0.000 | 0.939 | 0.376 ± 0.514 | 0.264677 |
| AdaptiveKL | 0.000 | 0.925 | 0.000 | 0.000 | 0.939 | 0.373 ± 0.511 | 0.260693 |
| Count | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000000 |
| CountGlobal | 0.000 | 0.932 | 0.000 | 0.932 | 0.939 | 0.561 ± 0.512 | 0.262009 |
| 熵 0.01 | 0.000 | 0.000 | 0.000 | 0.946 | 0.939 | 0.377 ± 0.516 | 0.266700 |
| SB3 2.8.0 复跑 | 0.939 | 0.946 | 0.000 | 0.954 | 0.000 | 0.568 ± 0.518 | 0.268744 |
| VecEnv | 0.000 | 0.000 | 0.000 | 0.000 | 0.939 | 0.188 ± 0.420 | 0.176452 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.896 | 0.932 | 0.000 | 0.932 | 0.883 | 0.729 ± 0.408 | 0.166419 |
| Ortho | 0.000 | 0.210 | 0.304 | 0.787 | 0.782 | 0.417 ± 0.353 | 0.124946 |
| LinearLR | 0.000 | 0.939 | 0.000 | 0.946 | 0.946 | 0.566 ± 0.517 | 0.267349 |
| Tanh | 0.528 | 0.939 | 0.000 | 0.496 | 0.939 | 0.581 ± 0.389 | 0.151085 |
| AdaptiveKL | 0.000 | 0.056 | 0.000 | 0.000 | 0.714 | 0.154 ± 0.314 | 0.098573 |
| Count | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000000 |
| CountGlobal | 0.000 | 0.939 | 0.000 | 0.839 | 0.902 | 0.536 ± 0.491 | 0.240628 |
| 熵 0.01 | 0.000 | 0.000 | 0.000 | 0.587 | 0.750 | 0.267 ± 0.371 | 0.137458 |
| SB3 2.8.0 复跑 | 0.733 | 0.339 | 0.533 | 0.682 | 0.528 | 0.563 ± 0.154 | 0.023787 |
| VecEnv | 0.000 | 0.000 | 0.000 | 0.000 | 0.939 | 0.188 ± 0.420 | 0.176452 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 0.000 | 0.932 | 0.000 | 0.932 | 0.939 | 0.561 ± 0.512 | 0.262009 |
| Ortho | 0.000 | 0.000 | 0.000 | 0.939 | 0.954 | 0.379 ± 0.518 | 0.268744 |
| LinearLR | 0.000 | 0.939 | 0.000 | 0.946 | 0.946 | 0.566 ± 0.517 | 0.267376 |
| Tanh | 0.000 | 0.939 | 0.000 | 0.000 | 0.939 | 0.376 ± 0.514 | 0.264677 |
| AdaptiveKL | 0.000 | 0.925 | 0.000 | 0.000 | 0.939 | 0.373 ± 0.511 | 0.260693 |
| Count | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000000 |
| CountGlobal | 0.000 | 0.932 | 0.000 | 0.932 | 0.939 | 0.561 ± 0.512 | 0.262009 |
| 熵 0.01 | 0.000 | 0.000 | 0.000 | 0.946 | 0.939 | 0.377 ± 0.516 | 0.266700 |
| SB3 2.8.0 复跑 | 0.939 | 0.946 | 0.000 | 0.954 | 0.000 | 0.568 ± 0.518 | 0.268744 |
| VecEnv | 0.000 | 0.000 | 0.000 | 0.000 | 0.939 | 0.188 ± 0.420 | 0.176452 |

</details>

### Walker 历史专题 · 2,000 次更新

每种子 4,096,000 个环境步。达标线为连续 50 次在线回报的均值 ≥ 250，从第 50 次更新开始检查。

[查看 Walker 编号与全部参数](#walker-keys)。A 是本专题的起点，配对列按改变单个因素选择参照。

![Walker 专题 学习曲线](figures/curve_history.png)

| 方案 | n | 最后 | 末 50 | 固定 30 | AUC/N | 半数达标 | 达标数 | 达标者中位数 | 分钟 | 对照 | 差 · 胜出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A · 固定 LR · 熵 0.01 | 5 | 205.77 ± 171.83 | 233.07 ± 83.82 | 211.38 ± 144.84 | 170.69 | 533 | 5/5 | 533 | 35.8 | — | — |
| E · 固定 LR · 熵 0.001 | 5 | 173.35 ± 185.81 | 283.16 ± 23.25 | 284.70 ± 15.65 | 227.97 | 502 | 5/5 | 502 | 37.6 | A · 固定 LR · 熵 0.01 | +73.31 · 4/5 |
| B · 固定 LR · 熵 0 | 5 | 305.83 ± 4.37 | 288.48 ± 18.02 | 281.57 ± 18.05 | 219.55 | 496 | 5/5 | 496 | 39.0 | E · 固定 LR · 熵 0.001 | -3.12 · 2/5 |
| C · 衰减 LR · 熵 0.01 | 5 | 228.48 ± 122.89 | 223.27 ± 82.17 | 223.78 ± 98.02 | 138.48 | 1077 | 3/5 | 734 | 40.6 | A · 固定 LR · 熵 0.01 | +12.40 · 3/5 |
| F · 衰减 LR · 熵 0.001 | 5 | 162.81 ± 181.48 | 250.62 ± 61.66 | 272.20 ± 33.66 | 197.68 | 501 | 5/5 | 501 | 38.2 | C · 衰减 LR · 熵 0.01 | +48.42 · 4/5 |
| D · 衰减 LR · 熵 0 | 5 | 213.54 ± 171.94 | 228.26 ± 48.54 | 204.53 ± 160.54 | 183.51 | 707 | 5/5 | 707 | 41.0 | F · 衰减 LR · 熵 0.001 | -67.68 · 1/5 |
| P2 · 线性均值 + clip | 5 | 287.16 ± 6.54 | 270.70 ± 11.07 | 268.51 ± 17.77 | 240.09 | 274 | 5/5 | 274 | 39.8 | B · 固定 LR · 熵 0 | -13.06 · 1/5 |
| P3 · tanh 均值 + tanh | 5 | 303.57 ± 6.44 | 283.82 ± 34.41 | 280.23 ± 23.98 | 239.83 | 327 | 5/5 | 327 | 43.4 | B · 固定 LR · 熵 0 | -1.34 · 1/5 |
| P4 · 线性均值 + tanh | 5 | 251.36 ± 91.49 | 284.15 ± 9.17 | 288.23 ± 7.39 | 256.32 | 233 | 5/5 | 233 | 38.3 | P2 · 线性均值 + clip | +19.73 · 5/5 |
| P4-E · P4 + 熵 0.001 | 5 | 281.74 ± 2.33 | 263.25 ± 14.06 | 257.08 ± 12.44 | 231.61 | 339 | 5/5 | 339 | 38.5 | P4 · 线性均值 + tanh | -31.16 · 0/5 |
| V2 · 单环境 · GAE 256 | 5 | 153.42 ± 192.29 | 254.72 ± 57.61 | 199.45 ± 172.08 | 246.71 | 268 | 5/5 | 268 | 38.4 | P4 · 线性均值 + tanh | -88.78 · 1/5 |
| V3 · 8 环境 × 256 | 5 | 296.72 ± 3.36 | 270.14 ± 28.18 | 284.27 ± 10.58 | 235.50 | 311 | 5/5 | 311 | 37.8 | V2 · 单环境 · GAE 256 | +84.82 · 4/5 |

<details class="seed-detail" markdown="1">
<summary>展开 Walker 专题 的三个口径、所有训练种子及样本方差</summary>

**最后一次单回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A · 固定 LR · 熵 0.01 | 285.32 | -101.59 | 279.80 | 283.04 | 282.29 | 205.77 ± 171.83 | 29526.2496 |
| E · 固定 LR · 熵 0.001 | 303.31 | 47.57 | 306.96 | 302.00 | -93.10 | 173.35 ± 185.81 | 34527.0198 |
| B · 固定 LR · 熵 0 | 305.81 | 300.06 | 304.90 | 312.32 | 306.05 | 305.83 ± 4.37 | 19.1055 |
| C · 衰减 LR · 熵 0.01 | 281.55 | 283.89 | 279.21 | 289.00 | 8.74 | 228.48 ± 122.89 | 15101.7409 |
| F · 衰减 LR · 熵 0.001 | 296.14 | 293.83 | -75.72 | 9.25 | 290.56 | 162.81 ± 181.48 | 32934.7924 |
| D · 衰减 LR · 熵 0 | 296.23 | -93.84 | 285.50 | 283.13 | 296.67 | 213.54 ± 171.94 | 29563.2247 |
| P2 · 线性均值 + clip | 279.02 | 289.96 | 295.43 | 289.17 | 282.21 | 287.16 ± 6.54 | 42.7650 |
| P3 · tanh 均值 + tanh | 305.09 | 297.42 | 305.21 | 312.78 | 297.37 | 303.57 ± 6.44 | 41.5329 |
| P4 · 线性均值 + tanh | 287.01 | 292.40 | 87.83 | 291.73 | 297.81 | 251.36 ± 91.49 | 8371.2112 |
| P4-E · P4 + 熵 0.001 | 285.26 | 279.31 | 281.86 | 279.96 | 282.33 | 281.74 ± 2.33 | 5.4519 |
| V2 · 单环境 · GAE 256 | 300.35 | -133.33 | 41.81 | 276.47 | 281.80 | 153.42 ± 192.29 | 36974.0897 |
| V3 · 8 环境 × 256 | 301.78 | 297.02 | 293.49 | 297.49 | 293.82 | 296.72 ± 3.36 | 11.2690 |

**最后 50 次在线均值**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A · 固定 LR · 熵 0.01 | 284.53 | 84.12 | 258.03 | 271.79 | 266.90 | 233.07 ± 83.82 | 7025.2770 |
| E · 固定 LR · 熵 0.001 | 304.17 | 286.48 | 306.53 | 262.97 | 255.66 | 283.16 ± 23.25 | 540.7438 |
| B · 固定 LR · 熵 0 | 301.87 | 258.66 | 285.23 | 294.74 | 301.92 | 288.48 ± 18.02 | 324.6919 |
| C · 衰减 LR · 熵 0.01 | 274.85 | 201.84 | 88.51 | 286.89 | 264.28 | 223.27 ± 82.17 | 6752.2513 |
| F · 衰减 LR · 熵 0.001 | 294.20 | 287.93 | 149.30 | 234.00 | 287.68 | 250.62 ± 61.66 | 3801.4211 |
| D · 衰减 LR · 熵 0 | 261.98 | 204.43 | 185.70 | 192.76 | 296.43 | 228.26 ± 48.54 | 2355.7919 |
| P2 · 线性均值 + clip | 270.18 | 287.83 | 258.06 | 272.51 | 264.91 | 270.70 ± 11.07 | 122.6078 |
| P3 · tanh 均值 + tanh | 288.73 | 298.14 | 224.08 | 311.74 | 296.42 | 283.82 ± 34.41 | 1183.9549 |
| P4 · 线性均值 + tanh | 270.47 | 279.77 | 292.72 | 286.48 | 291.30 | 284.15 ± 9.17 | 84.0426 |
| P4-E · P4 + 熵 0.001 | 255.18 | 244.27 | 265.27 | 280.64 | 270.87 | 263.25 ± 14.06 | 197.5549 |
| V2 · 单环境 · GAE 256 | 295.22 | 152.85 | 273.90 | 275.38 | 276.25 | 254.72 ± 57.61 | 3318.9980 |
| V3 · 8 环境 × 256 | 237.07 | 244.77 | 275.52 | 297.15 | 296.20 | 270.14 ± 28.18 | 793.9022 |

**最终权重固定 30 回合**

| 方案 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | 均值 ± SD | 方差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A · 固定 LR · 熵 0.01 | 274.37 | -47.61 | 272.49 | 283.55 | 274.10 | 211.38 ± 144.84 | 20979.9482 |
| E · 固定 LR · 熵 0.001 | 292.86 | 265.18 | 306.03 | 283.43 | 275.97 | 284.70 ± 15.65 | 245.0645 |
| B · 固定 LR · 熵 0 | 277.47 | 293.91 | 263.81 | 266.66 | 306.01 | 281.57 ± 18.05 | 325.9736 |
| C · 衰减 LR · 熵 0.01 | 282.91 | 224.15 | 54.07 | 284.30 | 273.47 | 223.78 ± 98.02 | 9607.0977 |
| F · 衰减 LR · 熵 0.001 | 294.87 | 295.22 | 263.10 | 216.92 | 290.90 | 272.20 ± 33.66 | 1133.0004 |
| D · 衰减 LR · 熵 0 | 281.24 | -81.44 | 250.78 | 283.69 | 288.37 | 204.53 ± 160.54 | 25774.1395 |
| P2 · 线性均值 + clip | 271.57 | 288.46 | 241.12 | 277.62 | 263.77 | 268.51 ± 17.77 | 315.7194 |
| P3 · tanh 均值 + tanh | 258.01 | 287.65 | 255.02 | 312.81 | 287.68 | 280.23 ± 23.98 | 575.2306 |
| P4 · 线性均值 + tanh | 275.92 | 293.33 | 289.10 | 288.25 | 294.57 | 288.23 ± 7.39 | 54.6538 |
| P4-E · P4 + 熵 0.001 | 244.59 | 244.23 | 272.85 | 260.60 | 263.12 | 257.08 ± 12.44 | 154.6909 |
| V2 · 单环境 · GAE 256 | 293.76 | -107.45 | 257.85 | 270.83 | 282.27 | 199.45 ± 172.08 | 29612.0564 |
| V3 · 8 环境 × 256 | 278.53 | 269.52 | 293.53 | 285.01 | 294.78 | 284.27 ± 10.58 | 111.8441 |

</details>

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

| 方案 | 区间 | Actor LR | KL | 近似 KL | 裁剪比例 | 熵 | Actor 梯度 | Critic 梯度 | EV | σ | 贴边率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P4 | 前 488 | 0.0003 | 0.9229 | 1.669 | 0.7729 | 23.66 | 17.23 | 1.073e+04 | 0.9517 | 0.9733 | 0.5634 |
| P4 | 末 50 | 0.0003 | 8.435 | 10.1 | 0.8541 | 20.07 | 27.94 | 8631 | 0.9601 | 0.7952 | 0.7938 |
| AdaptiveKL | 前 488 | 1e-05 | 0.01376 | 0.01702 | 0.1816 | 24.02 | 31.59 | 1.225e+04 | 0.9477 | 0.9937 | 0.4916 |
| AdaptiveKL | 末 50 | 1e-05 | 0.01484 | 0.01858 | 0.2098 | 23.28 | 37.31 | 7205 | 0.9735 | 0.952 | 0.5818 |
| ObsRMS | 前 488 | 0.0003 | 0.08957 | 0.1651 | 0.7343 | 20.53 | 2.978 | 929.4 | 0.9611 | 0.8122 | 0.165 |
| ObsRMS | 末 50 | 0.0003 | 0.5836 | 1.338 | 0.8134 | 1.814 | 8.417 | 2250 | 0.9301 | 0.2717 | 0.3492 |
| ObsRMS + AdaptiveKL | 前 488 | 7.407e-05 | 0.01477 | 0.02073 | 0.3256 | 22.72 | 3.162 | 1254 | 0.9488 | 0.9215 | 0.1411 |
| ObsRMS + AdaptiveKL | 末 50 | 2.634e-05 | 0.0136 | 0.01594 | 0.2472 | 19.59 | 6.508 | 3480 | 0.8787 | 0.7723 | 0.4164 |
| ObsRMS + LR 4e−5 | 前 488 | 4e-05 | 0.007904 | 0.00949 | 0.1427 | 23.77 | 2.356 | 864.6 | 0.9608 | 0.9792 | 0.1491 |
| ObsRMS + LR 4e−5 | 末 50 | 4e-05 | 0.01639 | 0.01874 | 0.2795 | 20.76 | 5.718 | 3392 | 0.8686 | 0.8246 | 0.4696 |

数据仅取 Humanoid 的种子 3、4。先算每种子阶段中位数，再对两个种子求均值。贴边率在对应区间按比例取均值，σ 是各维阶段中位数的平均。EV 使用更新前的价值估计。横向比较时注意 17 维联合 KL 和 4 维联合 KL 的尺度不同。[所有可用诊断和逐维 σ](data/diagnostics.csv)包含前 488、末 50 和全程三段，短任务以现有长度为限。

在这两个种子上，ObsRMS 末 50 次的联合 KL 约 0.584，而叠加 AdaptiveKL 后约 0.014。两组价值解释方差均较高，表现仍有差距，说明只看 EV 容易遗漏策略更新幅度。AdaptiveKL 以 0.01 为目标，若 KL>0.02，下一轮策略 LR 除以 1.5。若 0<KL<0.005 则乘以 1.5。范围 [1e−5,1e−3]，Critic 不跟随。这是 FreeRL 实验规则，跨任务还需核验阈值。

</details>

<details markdown="1">
<summary>跨环境 · KL 和学习率的训练轨迹</summary>

以 LunarLander 为例。三个 ObsRMS + AdaptiveKL 模型的末 50 次 Actor 学习率中位数分别约为 0.000667、0.000444、0.000444，都高于 P4 的 0.0003。三者 KL 中位数都贴近 0.01，固定复评却全部低于同种子的 ObsRMS。Humanoid 上同一规则反而把步长压低。满足目标 KL 只能说明策略变化幅度接近目标，不能保证更新方向对任务有利。单独的 LunarLander ObsRMS 在 seed 0–2 缺少这一组诊断，所以还不能用配对 KL 证明回报下降的原因。

下表覆盖全部有更新诊断的配置。各列对每个种子截至该次更新的最近 50 次按上一节的方法汇总，再对种子等权平均。截止位置有多个值时按种子顺序排列。Seaquest 在这里统计 500 万步主实验，千万步结果见[延长训练](#sea-budget)。缺列显示为破折号，完整的每个种子和三个区间见 [diagnostics.csv](data/diagnostics.csv)。

| 任务 | 配置 | 训练 seed | 截止更新 | Actor LR | KL | 超界比例 | 熵 | EV | σ | 采样贴边率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LunarLander | P4 | 3,4 | 500 | 0.0003 | 0.005788 | 0.06067 | 0.5477 | 0.8982 | — | — |
| LunarLander | ObsRMS | 3,4 | 500 | 0.0003 | 0.005524 | 0.05933 | 0.3707 | 0.94 | — | — |
| LunarLander | ActorHead | 0,1,2 | 500 | 0.0003 | 0.005351 | 0.06193 | 0.6438 | 0.8471 | — | — |
| LunarLander | AdamEps | 0,1,2 | 500 | 0.0003 | 0.005457 | 0.0577 | 0.6718 | 0.7817 | — | — |
| LunarLander | AdaptiveKL | 0,1,2 | 500 | 0.0007778 | 0.009164 | 0.09945 | 0.5701 | 0.8202 | — | — |
| LunarLander | ObsRMS + AdaptiveKL | 0,1,2 | 500 | 0.0005185 | 0.00972 | 0.06868 | 0.3716 | 0.8521 | — | — |
| BipedalWalker | ActorHead | 0,1,2 | 2000 | 0.0003 | 0.01673 | 0.2283 | 5.072 | 0.3024 | 0.8777 | 0.4578 |
| BipedalWalker | AdamEps | 0,1,2 | 2000 | 0.0003 | 0.01554 | 0.2164 | 4.887 | 0.313 | 0.8503 | 0.4421 |
| BipedalWalker | Std05 | 0,1,2 | 2000 | 0.0003 | 0.05239 | 0.3888 | -4.682 | 0.678 | 0.1606 | 0.06352 |
| BipedalWalker | LogStdM1 | 0,1,2 | 2000 | 0.0003 | 0.05333 | 0.442 | -7.456 | 0.9331 | 0.03802 | 0.008864 |
| BipedalWalker | AdaptiveKL | 0,1,2 | 2000 | 9.328e-05 | 0.01058 | 0.1548 | 2.931 | 0.4468 | 0.5109 | 0.2344 |
| Humanoid | P4 | 3,4 | 2442 | 0.0003 | 8.435 | 0.8541 | 20.07 | 0.9601 | 0.7952 | 0.7938 |
| Humanoid | ObsRMS | 3,4 | 2442 | 0.0003 | 0.5836 | 0.8134 | 1.814 | 0.9301 | 0.2717 | 0.3492 |
| Humanoid | LinearLR | 3,4 | 2442 | 3.133e-06 | 0.005783 | 0.09106 | 15.95 | 0.9813 | 0.6224 | 0.6472 |
| Humanoid | ActorHead | 0,1,2 | 2442 | 0.0003 | 2.9 | 0.9011 | 8.284 | 0.9582 | 0.399 | 0.5367 |
| Humanoid | AdamEps | 0,1,2 | 2442 | 0.0003 | 4.26 | 0.8813 | 15.62 | 0.9584 | 0.6099 | 0.7094 |
| Humanoid | Std05 | 0,1,2 | 2442 | 0.0003 | 7.802 | 0.8712 | 10.3 | 0.9603 | 0.4509 | 0.6086 |
| Humanoid | LogStdM1 | 0,1,2 | 2442 | 0.0003 | 4.178 | 0.8705 | 10.81 | 0.9637 | 0.4705 | 0.6213 |
| Humanoid | AdaptiveKL | 0,1,2,3,4 | 2442 | 1e-05 | 0.01514 | 0.2165 | 23.27 | 0.9733 | 0.9514 | 0.6137 |
| Humanoid | ObsRMS + AdaptiveKL | 0,1,2,3,4 | 2442 | 2.634e-05 | 0.01329 | 0.2418 | 19.53 | 0.8155 | 0.7687 | 0.4062 |
| Humanoid | ObsRMS + LR 4e−5 | 0,1,2,3,4 | 2442 | 4e-05 | 0.01627 | 0.2811 | 20.68 | 0.8218 | 0.8208 | 0.4397 |
| Humanoid | ObsRMS + Std05 | 0,1,2 | 2442 | 0.0003 | 0.9243 | 0.8639 | -4.197 | 0.9404 | 0.1935 | 0.2597 |
| MultiRoom N6 | AdaptiveKL | 0,1,2,3,4 | 1465 | 0.0005037 | 0.009143 | 0.09971 | 0.6722 | 0.008933 | — | — |
| MultiRoom N6 | CountGlobal | 0,1,2,3,4 | 1465 | 0.0003 | 0.01531 | 0.141 | 0.3648 | 0.2228 | — | — |
| Seaquest | P4 + CNN | 0,1,2,3,4 | 2442 | 0.0003 | 0.05783 | 0.2395 | 0.4723 | 0.8774 | — | — |
| DistShift | P4 | 3,4 | 245 | 0.0003 | 8.011e-08 | 0 | 0.0001632 | 1 | — | — |
| DistShift | Ortho | 0,1,2,3,4 | 245 | 0.0003 | 0.005445 | 0.04019 | 0.1886 | -0.3861 | — | — |
| DistShift | LinearLR | 0,1,2,3,4 | 245 | 3.122e-05 | 0.0002308 | 0.0001953 | 0.1315 | — | — | — |
| DistShift | Tanh | 0,1,2,3,4 | 245 | 0.0003 | 0.005448 | 0.0459 | 0.1753 | 0.3196 | — | — |
| DistShift | AdaptiveKL | 0,1,2,3,4 | 245 | 0.0009333 | 0.0001808 | 0.000293 | 0.001167 | -9.967 | — | — |
| DistShift | Count | 0,1,2,3,4 | 245 | 0.0003 | 0.004058 | 0.05347 | 0.3369 | -0.00139 | — | — |
| DistShift | CountGlobal | 0,1,2,3,4 | 245 | 0.0003 | 8.169e-07 | 0 | 0.0001869 | 0.712 | — | — |
| DistShift | 熵 0.01 | 0,1,2,3,4 | 245 | 0.0003 | 0.00818 | 0.08901 | 0.6022 | — | — | — |

[记录位置](PPO2.py#L402-L447)中 KL、熵、σ 和裁剪比例在整批优化结束后计算，采样贴边率用这一批更新前采到的动作。下表的最终模型贴边率则沿冻结策略确定性轨迹计算，分母和评估时刻不同。

</details>

<details markdown="1">
<summary>连续动作 · 贴边率、通关与超时</summary>

| 环境 | 配置 | 确定性贴边 % | 随机预期 % | 固定复评 | 通关 / 超时 / 摔倒 |
| --- | --- | --- | --- | --- | --- |
| BipedalWalker | P4 | 50.53 | 52.60 | 286.12 | 88 / 0 / 2 |
| BipedalWalker | AdaptiveKL | 20.41 | 22.47 | 269.81 | 79 / 0 / 11 |
| BipedalWalker | Std05 | 5.38 | 6.01 | 172.30 | 30 / 60 / 0 |
| BipedalWalker | LogStdM1 | 0.95 | 0.95 | 116.99 | 0 / 90 / 0 |
| Humanoid | P4 | 69.22 | 69.49 | 668.58 | — |
| Humanoid | AdaptiveKL | 63.01 | 63.46 | 769.62 | — |
| Humanoid | Std05 | 58.36 | 58.90 | 566.73 | — |
| Humanoid | LogStdM1 | 61.32 | 61.66 | 592.71 | — |
| Humanoid | ObsRMS | 41.84 | 42.29 | 3604.89 | — |
| Humanoid | ObsRMS + AdaptiveKL | 34.67 | 37.99 | 7308.16 | — |
| Humanoid | ObsRMS + Std05 | 23.78 | 24.12 | 3720.84 | — |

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

| 训练种子 | 原中断位置 | 实际复现位置 | 修正后 KL | 核对结果 |
| --- | --- | --- | --- | --- |
| 0 | 1064 | 1064 | 0.0146246 | 原记录一致，确认下溢 |
| 1 | 1725 | 1725 | 0.0359565 | 原记录一致，确认下溢 |
| 2 | 1217 | 1217 | 0.0435210 | 原记录一致，确认下溢 |

[Seaquest 新旧 KL 核对](logs/sea_humanoid_20261213_1652/progress.md) · [原始验证程序](components/seaquest_kl.py) · [断点续训验证](logs/sea_humanoid_20261213_1652/resume_check.md)。原始最佳模型缺少整个游戏现场。另行实验保存本局起点、随机数状态、帧和本局输入后，恢复时重放动作，完成下一次 2,048 步更新与评估逐项一致。本次[千万步续训入口](experiments/train_seaquest_10m.py)已单独接入游戏现场恢复。

</details>

### 数据与复现

[实验配置](data/hyperparameters.csv) · [逐模型原始数据](data/runs.json) · [统计结果](data/summary.csv) · [评估种子明细](data/fixed_returns.csv) · [Star 快照](data/stars.csv) · [公共成绩](data/benchmarks.csv) · [开源参数](data/recipes.csv) · [复现方法与实验记录](docs/REPRODUCE.md) · [扩展技术笔记](docs/PPO_task_guide.md)
