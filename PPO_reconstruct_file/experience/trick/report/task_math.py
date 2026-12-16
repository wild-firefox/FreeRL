"""把任务定义、奖励和公开依据按候选目录的顺序排成同一张表。"""
from collect import DATA, records
from tables import table


def task_math(catalog):
    definitions = records(DATA / 'task_math.csv')
    by_name = {r['环境']: r for r in definitions}
    names = [item['环境'] for item in catalog]
    if len(by_name) != len(definitions) or len(by_name) != len(names) or set(by_name) != set(names):
        raise ValueError('任务定义和候选目录必须一一对应')

    fields = ['奖励 rₜ', '奖励密度', '观测空间及范围', '动作空间及范围', '任务结构与决策时钟', '终止与截断']
    rows = []
    for task in catalog:
        name = task['环境']
        record = by_name[name]
        links = [f"[{name}]({task['来源']})"]
        if record['补充依据'] and record['补充依据'] != task['来源']:
            links.append(f"[细节]({record['补充依据']})")
        if record['配置']:
            links.append(f"[配置]({record['配置']})")
        row = [' · '.join(links), task['任务族'], f"{float(task['难度']):.1f}", *[record[f] for f in fields]]
        if any(not value or '|' in value or '\n' in value for value in row):
            raise ValueError(f'检查 {name} 的空白字段、换行或表格分隔符')
        rows.append(row)
    return table(['任务与出处', '任务族', '难度', *fields], rows)


def task_math_notes(catalog):
    """为读表保留必要记号。版本差异按公开实现标注。"""
    return """**读表方法**　ℝⁿ 表示声明为 n 维无界实数空间，实际观测仍受物理约束。±b 表示 [−b,b]。I(条件) 取 0 或 1。Δ 是这一步结束值减开始值。结构式概括已知奖励项，建议式用于自定义实验，均不推断未披露的权重。[下载奖励与空间定义](data/task_math.csv)。

- **控制任务**　a 是动作，∥a∥² 为动作分量平方和，∥a∥₁ 为绝对值之和。vₓ 是前向速度，H 表示动作后处于健康范围，F 是外部接触力。LunarLander 的 Φ = −100(∥位置∥ + ∥速度∥ + ∣倾角∣) + 10 × 着地脚数，m、s 为主引擎和侧引擎功率。
- **版本差异**　[Humanoid-v4](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v4.py) 默认观测 376 维，没有接触成本，默认在失稳终止步仍有 5 分存活奖。[v5](https://github.com/Farama-Foundation/Gymnasium/blob/v1.1.1/gymnasium/envs/mujoco/humanoid_v5.py) 为 348 维，恢复接触成本，仅健康步加 5 分。两者动作均为 17 维。MiniGrid 的 [N4-S5-v1](https://github.com/Farama-Foundation/Minigrid/blob/master/minigrid/__init__.py#L355-L366) 对应四间房，旧版 v0 实际注册为六间，不能用 v0 替代 v1。
- **网格和像素**　MiniGrid 的 t 从 1 起计。独热网格加朝向为 984 维。[ALE v5](https://ale.farama.org/environments/seaquest/) 每 4 帧决策一次，默认以 0.25 的概率沿用上一动作。表中为原始 RGB，Seaquest 的 84 像素方案输入为 4×84×84 的灰度帧，除以 255 后范围为 [0,1]。
- **机器人**　d 为目标距离，θ 为姿态误差。D、A 为接近和对齐得分，E 为能耗项。Tᵥ、Tω 为线速度和角速度的跟踪得分 exp(−误差平方和 / 0.25)，τ 是关节力矩。R、B、C 分别表示对应奖励、额外奖励和代价。[Isaac Gym](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/base/vec_task.py) 使用所列上游实现及配置示例。截止步数按配置预算展示，各论文可另设重置规则。"""
