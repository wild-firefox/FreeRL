"""按任务的直接考察项求最小集合。构建报告只读快照，单独运行此文件才会做一步交互。"""
from catalog import ABILITIES
from collect import DATA, records, write_csv
from tables import table


SHIFT = 'MiniGrid-DistShift1 → 2-v0'


def gym_ids(name):
    if name == SHIFT:
        return ('MiniGrid-DistShift1-v0', 'MiniGrid-DistShift2-v0')
    return (name,)


def probe():
    """记录能在当前版本直接创建、初始化并推进一步的标准环境。其他任务保留未核状态。"""
    import ale_py
    import gymnasium as gym
    import minigrid

    gym.register_envs(ale_py)
    ids = [env_id for row in records(DATA/'task_roles.csv') for env_id in gym_ids(row['环境'])]
    # MiniGrid 3.0.0 注册的是 N4-S5-v0。同一任务族的不同 ID 分开记录。
    ids.append('MiniGrid-MultiRoom-N4-S5-v0')
    rows = []
    for env_id in dict.fromkeys(ids):
        if env_id not in gym.registry:
            continue
        with gym.make(env_id) as env:
            env.reset(seed=0)
            env.action_space.seed(0)
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            if not env.observation_space.contains(obs):
                raise ValueError(f'Unexpected observation in {env_id}')
            rows.append(dict(env_id=env_id, seed=0, reward=reward, terminated=terminated,
                             truncated=truncated, gymnasium=gym.__version__,
                             minigrid=minigrid.__version__, ale_py=ale_py.__version__))
    return rows


def minimum_cover(rows, threshold=2):
    """仅按任务数优化。对每一种已覆盖列的组合，保留最少行数及达到它的选法数。"""
    best = {0: (0, 1)}
    target = 0
    for row in rows:
        mask = sum(1 << i for i, key in enumerate(ABILITIES) if row[key] >= threshold)
        target |= mask
        for before, (size, count) in list(best.items()):
            after = before | mask
            smallest, ways = best.get(after, (len(rows) + 1, 0))
            if size + 1 < smallest:
                best[after] = size + 1, count
            elif size + 1 == smallest:
                best[after] = smallest, ways + count
    return target.bit_count(), *best[target]


def coverage_plan(catalog):
    questions = {
        '运动平衡': ('Walker2d、Ant、Humanoid', '动作标准差和边界处理会改变步态吗'),
        '长程探索': ('MultiRoom N4、N6', '提高熵系数或加入访问计数奖励，能否更早首次到达目标'),
        '视觉噪声': ('Pong、Seaquest', '帧堆叠和卷积能否利用物体运动信息'),
        '动力学迁移': ('Humanoid-DR', '冻结策略后，质量或摩擦变化时能否保持平衡'),
        '地图迁移': ('DistShift1 → 2', '冻结策略换布局后能否继续避险'),
        '精细操作': ('Hand、ShadowHand', '动作尺度和目标误差怎样影响接触控制'),
        '持续任务': ('Pendulum、HalfCheetah、Hand', '外部时间截断时是否正确保留末状态价值'),
        '事件时钟': ('Queue-SMDP', '决策间隔变化时，折扣和累计奖励怎样定义'),
        '历史漂移': ('历史订单回放', '按时间留出测试，换一段时期表现怎样'),
    }
    rows = [[key, sum(r[key] == 2 for r in catalog), sum(r[key] == 1 for r in catalog),
             *questions[key]] for key in ABILITIES]
    ability_table = table(['考察能力', '直接', '部分', '代表任务', '可检验的问题'], rows)
    tested = {r['env_id'] for r in records(DATA/'coverage_probe_plan.csv')}
    ready = [r for r in catalog if all(k in tested for k in gym_ids(r['环境']))]
    direct, need, ways = minimum_cover(catalog)
    available, first, _ = minimum_cover(ready)
    core = [r for r in catalog if r['定位'] == '核心']
    evaluated = [r for r in catalog if r['定位'] in ('核心', '扩展', '验证')]
    # 对照正文给出的构造，防止日后改表后继续发布过期的最小集合。
    def check_example(pool, names, expected):
        selected = [r for r in pool if r['环境'] in names]
        if len(selected) != len(names) or minimum_cover(selected)[:2] != expected:
            raise ValueError(f'Coverage example no longer valid: {names}')

    base = {'Humanoid-v5', 'MiniGrid-MultiRoom-N6-v0', 'ALE/Seaquest-v5'}
    check_example(core, base, (3, 3))
    check_example(ready, base | {SHIFT, 'Pendulum-v1'}, (available, first))
    check_example(catalog, (base - {'Humanoid-v5'}) | {
        SHIFT, 'Humanoid-DR (自定义)', 'HandManipulateBlockDense-v1',
        'Queue-SMDP（建议自定义）', '历史订单执行（EPPO）'}, (direct, need))
    if minimum_cover(evaluated)[:2] != (4, 4):
        raise ValueError('Update the experimental coverage discussion')

    return f"""### 从 {len(catalog)} 项任务中找出重复考察的能力

Hopper 和 Humanoid 的关节数相差很大，却都要求智能体在运动中维持平衡。HalfCheetah 同样使用连续动作，但外部采样时间到了，任务仍可继续。这让它更适合检验时间截断处的价值估计。把这类区别逐项列出，得到下列九列。表中数字是任务数，一项任务可以出现在多行。

{ability_table}

### 这台机器最少要跑几项

每一列至少选一项能**直接考察**它的任务，再让所选任务总数尽可能少。部分覆盖不相加。例如 MultiRoom 的训练地图会变，但没有预先划分不同分布的训练图和测试图时，无法单独验证地图迁移。

**现有软件和硬件下，{first} 项可覆盖已确认能直接测试的 {available} 列。** 在 Core Ultra 9 275HX、RTX 5070 Laptop 8 GB 的平台上，用 CPU 逐项检查了环境创建、重置和一步交互。按目录中的确切版本匹配，{len(ready)} 项通过，两张 DistShift 地图合为一项。它们各自最多直接覆盖一列，因此至少需要 {first} 项。一个可选组合是 **Humanoid-v5、MultiRoom-N6、Seaquest、DistShift、Pendulum**。如要在持续运动中检验截断，可把 Pendulum 换成 HalfCheetah。

[一步交互记录](data/coverage_probe_plan.csv)只验证环境接口，完整训练还要检查网络、封装和预算。MiniGrid 3.0.0 注册的 N4-S5-v0 实际有六个房间，未注册的 N4-S5-v1 才是四个房间。若 N6 在多个种子上都没有成功样本，可先用四房间任务检查探索奖励，再用 N6 检验效果能否保持，两者分开计分。

**把目标扩大到全部 {direct} 列，按矩阵最少需要 {need} 项。** 长程探索、视觉噪声、动力学迁移、地图迁移、精细操作、事件时钟、历史漂移这七列在表中没有任何一行能直接兼顾两列，因而至少各需一项。上面的组合把 Humanoid 换成带动力学迁移测试的 Humanoid-DR，把 Pendulum 换成 HandManipulateBlockDense 同时测精细操作与持续任务，再补 Queue-SMDP 和历史订单回放，恰好达到下限。

按[覆盖矩阵的编码](data/task_roles.csv)和[最小集合计算](report/coverage_plan.py)，达到该下限的组合共 {ways} 种。这里最小化的是任务数，未按训练时间排序。完整方案还需要定义动力学扰动区间、配置手部模拟器、实现变间隔队列并取得按时间留出的历史数据。九列也未细分双臂协作、投掷等专项能力。

### 为什么先选三项，再加一项迁移和两项验证

- **核心三项**分别改变 PPO 面对的主要困难。Humanoid 暴露输入量纲与连续动作的影响，MultiRoom-N6 检验极少成功时的探索，Seaquest 检验像素表示与动作噪声。只看这三列，三项已达到最少数量。
- **DistShift** 增加第四列，先在原图训练，再冻结策略换图。**BipedalWalker** 用来检查连续动作参数化并选择 P4，**LunarLander** 用来复核低维离散控制。两者增加了对照，没有增加新的直接覆盖列。
- **现有六项实验直接覆盖 4/9。** 要补齐当前可交互的第五列，优先补持续任务。动力学迁移、精细操作、事件时钟和历史漂移还要各自安排验证。覆盖某列只表示实验能提出这个问题，效果仍要看结果。"""


if __name__ == '__main__':
    write_csv('coverage_probe_plan.csv', probe())
